/* learn.c — lectura de un dataset a la memoria de correcciones (ver memory.c).
 *
 * Entrada: .jsonl (una conversación por línea) o texto plano.
 *   JSONL: prompt|instruction|question|input  +  response|output|answer|completion,
 *          opcionales system y thinking|reasoning; o "messages":[{role,content}...].
 * Cada ejemplo se monta en ChatML (el formato del modelo) y solo se aprende
 * sobre la parte del asistente (pensamiento + respuesta).
 *
 * Fases: 1) lectura: se apunta lo que el modelo falla; 2) calibración de c y τ
 * sobre ejemplos apartados (no apuntados); 3) repasos de auto-corrección.
 */
#include "internal/g2b.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ── JSON mínimo (una línea, objeto plano o messages[]) ── */
static const char *json_find_key(const char *s, const char *key){
  size_t kl=strlen(key);
  for(const char *p=s; (p=strchr(p,'"'))!=NULL; p++){
    if(p>s && p[-1]=='\\') continue;
    if(strncmp(p+1,key,kl) || p[1+kl]!='"') continue;
    const char *q=p+2+kl; while(*q==' '||*q=='\t') q++;
    if(*q==':'){ q++; while(*q==' '||*q=='\t') q++; return q; }
  }
  return NULL;
}
static int hex4(const char *p, u32 *out){
  u32 v=0;
  for(int i=0;i<4;i++){ char c=p[i]; u32 d;
    if(c>='0'&&c<='9') d=(u32)(c-'0'); else if(c>='a'&&c<='f') d=(u32)(c-'a'+10);
    else if(c>='A'&&c<='F') d=(u32)(c-'A'+10); else return -1;
    v=v*16+d; }
  *out=v; return 0;
}
/* Cadena JSON en *pp → malloc UTF-8; avanza *pp tras la comilla de cierre. */
static char *json_string(const char **pp){
  const char *p=*pp; if(*p!='"') return NULL; p++;
  size_t cap=strlen(p)+1; char *o=malloc(cap); if(!o) return NULL; size_t n=0;
  while(*p && *p!='"'){
    if(*p!='\\'){ o[n++]=*p++; continue; }
    p++;
    switch(*p){
      case 'n': o[n++]='\n'; p++; break; case 't': o[n++]='\t'; p++; break;
      case 'r': o[n++]='\r'; p++; break; case 'b': o[n++]='\b'; p++; break;
      case 'f': o[n++]='\f'; p++; break;
      case 'u': { u32 cp;
        if(hex4(p+1,&cp)){ free(o); return NULL; } p+=5;
        if(cp>=0xD800 && cp<=0xDBFF && p[0]=='\\' && p[1]=='u'){ u32 lo;
          if(!hex4(p+2,&lo) && lo>=0xDC00 && lo<=0xDFFF){ cp=0x10000+((cp-0xD800)<<10)+(lo-0xDC00); p+=6; } }
        if(cp<0x80) o[n++]=(char)cp;
        else if(cp<0x800){ o[n++]=(char)(0xC0|(cp>>6)); o[n++]=(char)(0x80|(cp&0x3F)); }
        else if(cp<0x10000){ o[n++]=(char)(0xE0|(cp>>12)); o[n++]=(char)(0x80|((cp>>6)&0x3F)); o[n++]=(char)(0x80|(cp&0x3F)); }
        else { o[n++]=(char)(0xF0|(cp>>18)); o[n++]=(char)(0x80|((cp>>12)&0x3F)); o[n++]=(char)(0x80|((cp>>6)&0x3F)); o[n++]=(char)(0x80|(cp&0x3F)); }
      } break;
      case 0: free(o); return NULL;
      default: o[n++]=*p++; break; /* \" \\ \/ */
    }
  }
  if(*p!='"'){ free(o); return NULL; }
  o[n]=0; *pp=p+1;
  return o;
}
static char *json_get(const char *line, const char *const *keys){
  for(int i=0;keys[i];i++){
    const char *v=json_find_key(line,keys[i]);
    if(v && *v=='"'){ char *s=json_string(&v); if(s) return s; }
  }
  return NULL;
}

/* ── ejemplos tokenizados ── */
typedef struct { i32 *ids; i32 len, nc; } LearnEx;
typedef struct { i32 *v; i32 n, cap; } IVec;
static int iv_push(IVec *a, i32 x){
  if(a->n>=a->cap){ i32 c=a->cap?a->cap*2:256; i32 *t=realloc(a->v,(size_t)c*4); if(!t) return -1; a->v=t; a->cap=c; }
  a->v[a->n++]=x; return 0;
}
static int iv_text(IVec *a, Tokenizer *t, const char *s, i32 maxtok){
  i32 *ids=NULL; i32 n=tok_encode(t,s,&ids);
  if(maxtok>0 && n>maxtok) n=maxtok;
  int rc=0; for(i32 i=0;i<n && !rc;i++) rc=iv_push(a,ids[i]);
  free(ids); return rc;
}
enum { LE_MAXP=192, LE_MAXTH=96, LE_MAXT=224 }; /* tokens: pregunta, pensamiento, objetivo */
/* ChatML: <|im_start|>system..<|im_end|>\n<|im_start|>user..<|im_end|>\n<|im_start|>assistant\n
 *         <think>\n..\n</think>\n\n respuesta <|im_end|> */
static int build_example(Tokenizer *t, const char *sys, const char *user, const char *think,
                         const char *resp, LearnEx *ex){
  const i32 ims=tok_id(t,"<|im_start|>"), ime=tok_id(t,"<|im_end|>");
  const i32 ts=tok_id(t,"<think>"), te=tok_id(t,"</think>");
  IVec a; memset(&a,0,sizeof a); int rc=0;
  if(ims>=0 && ime>=0){
    if(sys && *sys){ rc|=iv_push(&a,ims); rc|=iv_text(&a,t,"system\n",0); rc|=iv_text(&a,t,sys,LE_MAXP);
                     rc|=iv_push(&a,ime); rc|=iv_text(&a,t,"\n",0); }
    rc|=iv_push(&a,ims); rc|=iv_text(&a,t,"user\n",0); rc|=iv_text(&a,t,user,LE_MAXP);
    rc|=iv_push(&a,ime); rc|=iv_text(&a,t,"\n",0);
    rc|=iv_push(&a,ims); rc|=iv_text(&a,t,"assistant\n",0);
    ex->nc=a.n;
    if(ts>=0 && te>=0){
      rc|=iv_push(&a,ts); rc|=iv_text(&a,t,"\n",0);
      if(think && *think){ rc|=iv_text(&a,t,think,LE_MAXTH); rc|=iv_text(&a,t,"\n",0); }
      else rc|=iv_text(&a,t,"\n",0);
      rc|=iv_push(&a,te); rc|=iv_text(&a,t,"\n\n",0);
    }
    i32 room=LE_MAXT-(a.n-ex->nc); if(room<8) room=8;
    i32 before=a.n; i32 *ids=NULL; i32 n=tok_encode(t,resp,&ids);
    for(i32 i=0;i<n && i<room && !rc;i++) rc=iv_push(&a,ids[i]);
    free(ids);
    if(!rc && a.n-before==n) rc=iv_push(&a,ime); /* respuesta completa: aprende también a terminar */
  } else { /* sin ChatML: texto llano */
    if(t->bos>=0) rc|=iv_push(&a,t->bos);
    rc|=iv_text(&a,t,user,LE_MAXP); rc|=iv_text(&a,t,"\n",0);
    ex->nc=a.n;
    rc|=iv_text(&a,t,resp,LE_MAXT);
  }
  if(rc || a.n-ex->nc<2){ free(a.v); return -1; }
  ex->ids=a.v; ex->len=a.n;
  return 0;
}
static const char *const K_USER[]={"prompt","instruction","question","input",NULL};
static const char *const K_RESP[]={"response","output","answer","completion",NULL};
static const char *const K_THINK[]={"thinking","reasoning","reasoning_content",NULL};
static const char *const K_SYS[]={"system",NULL};
static int example_from_json(Tokenizer *t, const char *line, LearnEx *ex){
  char *sys=json_get(line,K_SYS), *user=json_get(line,K_USER);
  char *resp=json_get(line,K_RESP), *think=json_get(line,K_THINK);
  const char *msgs=json_find_key(line,"messages");
  if(msgs && *msgs=='['){ /* un objeto {role,content} cada vez; gana el último de cada rol */
    static const char *const K_ROLE[]={"role",NULL}, *const K_CONTENT[]={"content",NULL};
    const int have_user=user!=NULL, have_resp=resp!=NULL;
    const char *p=msgs+1;
    for(;;){
      while(*p && *p!='{' && *p!=']') p++;
      if(*p!='{') break;
      const char *o=p; int depth=0, closed=0;
      for(;*p && !closed;p++){
        if(*p=='"'){ p++; while(*p && *p!='"'){ if(*p=='\\' && p[1]) p++; p++; } if(!*p) break; }
        else if(*p=='{') depth++;
        else if(*p=='}' && --depth==0) closed=1;
      }
      if(!closed) break;
      size_t L=(size_t)(p-o); char *obj=malloc(L+1); if(!obj) break;
      memcpy(obj,o,L); obj[L]=0;
      char *role=json_get(obj,K_ROLE), *content=json_get(obj,K_CONTENT);
      if(role && content){
        if(!strcmp(role,"system") && !sys){ sys=content; content=NULL; }
        else if(!strcmp(role,"user") && !have_user){ free(user); user=content; content=NULL; }
        else if(!strcmp(role,"assistant") && !have_resp){ free(resp); resp=content; content=NULL; }
      }
      free(role); free(content); free(obj);
    }
  }
  int rc=-1;
  if(user && resp && *resp) rc=build_example(t,sys,user,think,resp,ex);
  free(sys); free(user); free(resp); free(think);
  return rc;
}

/* ── motor ── */
typedef struct { double plm; f32 d2[MEM_K]; u8 wt[MEM_K], match[MEM_K]; u8 nk; } DevRec;
typedef struct {
  Model *m; CorrMem *M; f32 *logits, *states; int batched;
} LCtx;
/* Estados finales de un ejemplo: prefill con pf_states o forward secuencial. */
static int ex_states(LCtx *c, const LearnEx *ex){
  Model *m=c->m;
  if(ex->len>m->ctx) return -1;
  if(c->batched){
    m->pf_states=c->states;
    int rc=model_prefill(m,ex->ids,ex->len,0,NULL);
    m->pf_states=NULL;
    if(rc==0) return 0;
    if(rc<0) return -1;
    c->batched=0; /* arquitectura sin prefill batcheado */
  }
  for(i32 p=0;p<ex->len;p++){
    model_forward_ex(m,ex->ids[p],p,NULL,0);
    memcpy(c->states+(size_t)p*m->c.dim,model_final_state(m),(size_t)m->c.dim*sizeof(f32));
  }
  return 0;
}
/* Logits del modelo SOLO (sin memoria) para un estado; deja h' en m->hs.hp. */
static void lm_logits(LCtx *c, const f32 *h){
  Model *m=c->m;
  if(m->hs_on) hs_logits(&m->hs,h,c->logits);
  else {
    matmul(m->hs.hp,(f32*)h,(f32*)m->hs.T,m->c.dim,m->c.dim);
    CorrMem *keep=m->mem; m->mem=NULL;
    model_head(m,(f32*)h,c->logits,NULL);
    m->mem=keep;
  }
}
static i32 argmax_f(const f32 *a, i32 n){ i32 b=0; for(i32 i=1;i<n;i++) if(a[i]>a[b]) b=i; return b; }
static double prob_of(const f32 *lg, i32 n, i32 y){
  f32 mx=lg[0]; for(i32 v=1;v<n;v++) if(lg[v]>mx) mx=lg[v];
  double z=0; for(i32 v=0;v<n;v++){ f32 t=lg[v]-mx; if(t>-30.f) z+=exp((double)t); }
  return exp((double)(lg[y]-mx))/z;
}
static double dev_nll(const DevRec *R, long n, double cc, double tau){
  double tot=0;
  for(long i=0;i<n;i++){
    double sw=0, sm=0;
    for(int k=0;k<R[i].nk;k++){
      double w=(double)R[i].wt[k]/MEM_WT_ONE*exp(-(double)R[i].d2[k]/tau);
      sw+=w; if(R[i].match[k]) sm+=w;
    }
    double p=(cc*R[i].plm+sm)/(cc+sw); if(p<1e-12) p=1e-12;
    tot-=log(p);
  }
  return n?tot/n:0.0;
}
static int cmp_f32(const void *a, const void *b){ f32 x=*(const f32*)a, y=*(const f32*)b; return (x>y)-(x<y); }
/* Calibra c y τ sobre los ejemplos apartados; devuelve la pérdida con memoria. */
static double calibrate(LCtx *c, const LearnEx *dev, i32 ndev, double *base_out){
  Model *m=c->m; CorrMem *M=c->M;
  long cap=0, n=0; DevRec *R=NULL;
  for(i32 e=0;e<ndev;e++){
    if(ex_states(c,&dev[e])) continue;
    for(i32 p=dev[e].nc-1;p<dev[e].len-1;p++){
      const i32 y=dev[e].ids[p+1];
      if(n>=cap){ cap=cap?cap*2:4096; DevRec *t=realloc(R,(size_t)cap*sizeof(DevRec)); if(!t){ free(R); return -1.0; } R=t; }
      DevRec *r=&R[n++];
      lm_logits(c,c->states+(size_t)p*m->c.dim);
      r->plm=prob_of(c->logits,m->c.vocab,y);
      MemHit hit[MEM_K]; i32 nk=mem_knn(M,m->hs.hp,hit); r->nk=(u8)nk;
      for(i32 k=0;k<nk;k++){ r->d2[k]=hit[k].d2; r->wt[k]=M->wt[hit[k].idx]; r->match[k]=(M->val[hit[k].idx]==y); }
    }
  }
  if(!n){ free(R); return -1.0; }
  f32 *nn=malloc((size_t)n*4); double med=1.0;
  if(nn){ long k=0; for(long i=0;i<n;i++) if(R[i].nk) nn[k++]=R[i].d2[0];
          if(k){ qsort(nn,(size_t)k,4,cmp_f32); med=nn[k/2]; if(!(med>1e-9)) med=1e-9; } free(nn); }
  static const double cs[]={0.5,1,2,4,8,16,32}, ts[]={0.0625,0.125,0.25,0.5,1,2,4};
  double best=1e300, bc=8, bt=med;
  for(unsigned a=0;a<sizeof cs/sizeof cs[0];a++) for(unsigned b=0;b<sizeof ts/sizeof ts[0];b++){
    double v=dev_nll(R,n,cs[a],ts[b]*med); if(v<best){ best=v; bc=cs[a]; bt=ts[b]*med; }
  }
  if(base_out) *base_out=dev_nll(R,n,1.0,1e-30);
  M->c=(f32)bc; M->tau=(f32)bt;
  free(R);
  return best;
}

int learn_file(Model *m, const char *data_path, const char *out_path, int passes, int max_examples, int kd){
  if(!m || !data_path || !out_path) return -1;
  if(!m->tok){ fprintf(stderr,"learn: model has no tokenizer\n"); return -1; }
  if(!m->hs.T){ fprintf(stderr,"learn: needs a model packed with --fast-head (the memory keys live in its rotated basis)\n"); return -1; }
  if(kd<=0) kd=64;
  if(passes<1) passes=1;
  char *text=NULL; size_t tlen=0;
  if(os_read_file(data_path,&text,&tlen) || !tlen){ fprintf(stderr,"learn: cannot read %s\n",data_path); free(text); return -1; }
  /* 1) ejemplos */
  LearnEx *ex=NULL; i32 nex=0, capex=0; int rc=-1;
  size_t dl=strlen(data_path); int jsonl = dl>=6 && (!strcmp(data_path+dl-6,".jsonl") || !strcmp(data_path+dl-5,".json"));
  if(jsonl){
    char *line=text;
    while(line && *line && (max_examples<=0 || nex<max_examples)){
      char *nl=strchr(line,'\n'); if(nl) *nl=0;
      LearnEx e; memset(&e,0,sizeof e);
      if(*line && !example_from_json(m->tok,line,&e)){
        if(nex>=capex){ capex=capex?capex*2:256; LearnEx *t=realloc(ex,(size_t)capex*sizeof *ex); if(!t){ free(e.ids); goto done; } ex=t; }
        ex[nex++]=e;
      }
      line=nl?nl+1:NULL;
    }
  } else { /* texto plano: ventanas consecutivas; los 16 primeros tokens son solo contexto */
    i32 *ids=NULL; i32 n=tok_encode(m->tok,text,&ids); const i32 W=448;
    for(i32 b=0;b+32<n && (max_examples<=0 || nex<max_examples);b+=W){
      LearnEx e; e.len=n-b<W?n-b:W; e.nc=16; e.ids=malloc((size_t)e.len*4);
      if(!e.ids) break;
      memcpy(e.ids,ids+b,(size_t)e.len*4);
      if(nex>=capex){ capex=capex?capex*2:256; LearnEx *t=realloc(ex,(size_t)capex*sizeof *ex); if(!t){ free(e.ids); break; } ex=t; }
      ex[nex++]=e;
    }
    free(ids);
  }
  if(nex<4){ fprintf(stderr,"learn: too few usable examples (%d)\n",nex); goto done; }
  /* apartados para calibrar: 1 de cada 10 (máx. 64); no se apuntan */
  i32 ndev=0, ntr=0; LearnEx *dev=malloc((size_t)nex*sizeof *dev), *tr=malloc((size_t)nex*sizeof *tr);
  if(!dev||!tr){ free(dev); free(tr); goto done; }
  for(i32 i=0;i<nex;i++){ if(i%10==9 && ndev<64) dev[ndev++]=ex[i]; else tr[ntr++]=ex[i]; }
  if(!ndev){ dev[ndev++]=tr[--ntr]; }
  if(model_set_ctx(m,512)){ free(dev); free(tr); goto done; }
  CorrMem *M=calloc(1,sizeof *M);
  LCtx c; memset(&c,0,sizeof c); c.m=m; c.M=M; c.batched=1;
  c.logits=malloc((size_t)m->c.vocab*4); c.states=malloc((size_t)m->ctx*(size_t)m->c.dim*4);
  CorrMem *prev=m->mem; m->mem=NULL; /* durante la lectura manda el modelo solo */
  if(!M || !c.logits || !c.states || mem_init(M,kd,m->c.dim,m->c.vocab)) goto done2;
  /* escala de las claves con el primer ejemplo */
  { f32 *rows=malloc((size_t)tr[0].len*(size_t)kd*4); i32 nr=0;
    if(!rows || ex_states(&c,&tr[0])){ free(rows); goto done2; }
    for(i32 p=tr[0].nc-1;p<tr[0].len-1;p++){ lm_logits(&c,c.states+(size_t)p*m->c.dim); memcpy(rows+(size_t)nr*kd,m->hs.hp,(size_t)kd*4); nr++; }
    mem_fit_scale(M,rows,nr); free(rows); }
  /* 2) lectura: apuntar lo que el modelo falla */
  long ntok=0, nerr=0;
  for(i32 e=0;e<ntr;e++){
    if(ex_states(&c,&tr[e])) continue;
    for(i32 p=tr[e].nc-1;p<tr[e].len-1;p++){
      const i32 y=tr[e].ids[p+1];
      lm_logits(&c,c.states+(size_t)p*m->c.dim);
      ntok++;
      if(argmax_f(c.logits,m->c.vocab)!=y){ nerr++; if(mem_add(M,m->hs.hp,y)) goto done2; }
    }
    if((e+1)%50==0 || e+1==ntr) fprintf(stderr,"\rlearn: read %d/%d examples, %ld tokens, %d notes",e+1,ntr,ntok,M->n);
  }
  fprintf(stderr,"\n");
  if(!ntok) goto done2;
  double base=0, cur=calibrate(&c,dev,ndev,&base);
  fprintf(stderr,"learn: pass 1: model was wrong on %.1f%% of %ld tokens -> %d notes (%.1f MB)\n",
    100.0*nerr/ntok,ntok,M->n,(double)M->n*(kd+5)/1048576.0);
  fprintf(stderr,"learn: held-out loss %.4f -> %.4f (c=%.1f tau=%.4f)\n",base,cur,M->c,M->tau);
  /* 3) repasos de auto-corrección */
  for(int ps=2; ps<=passes; ps++){
    const i32 n0=M->n; u8 *wt0=malloc((size_t)n0?(size_t)n0:1); const f32 c0=M->c, t0=M->tau;
    if(!wt0) break;
    memcpy(wt0,M->wt,(size_t)n0);
    long tk=0, wrong=0, boosted=0, added=0;
    for(i32 e=0;e<ntr;e++){
      if(ex_states(&c,&tr[e])) continue;
      for(i32 p=tr[e].nc-1;p<tr[e].len-1;p++){
        const i32 y=tr[e].ids[p+1];
        lm_logits(&c,c.states+(size_t)p*m->c.dim);
        MemHit hit[MEM_K]; i32 nk=mem_knn(M,m->hs.hp,hit);
        mem_mix(M,m->hs.hp,c.logits,hit,nk);
        tk++;
        if(argmax_f(c.logits,m->c.vocab)==y) continue;
        wrong++;
        i32 own=-1; /* ¿ya hay un apunte de este mismo estado con el token correcto? */
        for(i32 k=0;k<nk && hit[k].d2<=1e-9f;k++) if(M->val[hit[k].idx]==y){ own=hit[k].idx; break; }
        if(own>=0){ i32 w=M->wt[own]*2; M->wt[own]=(u8)(w>255?255:w); boosted++; }
        else { if(mem_add(M,m->hs.hp,y)) break; added++; }
      }
      if((e+1)%50==0 || e+1==ntr) fprintf(stderr,"\rlearn: review %d: %d/%d examples",ps,e+1,ntr);
    }
    fprintf(stderr,"\n");
    double nxt=calibrate(&c,dev,ndev,NULL);
    fprintf(stderr,"learn: pass %d: still wrong %.1f%% -> reinforced %ld notes, added %ld counter-notes; held-out loss %.4f -> %.4f\n",
      ps,tk?100.0*wrong/tk:0.0,boosted,added,cur,nxt);
    if(!(nxt<cur-1e-4)){ /* el repaso no ayuda fuera de lo leído: deshacerlo y parar */
      M->n=n0; memcpy(M->wt,wt0,(size_t)n0); M->c=c0; M->tau=t0; free(wt0);
      fprintf(stderr,"learn: review %d did not help on held-out text - undone\n",ps);
      break;
    }
    cur=nxt; free(wt0);
  }
  if(mem_save(M,out_path)){ fprintf(stderr,"learn: cannot write %s\n",out_path); goto done2; }
  fprintf(stderr,"learn: wrote %s (%d notes, %d-dim keys, c=%.1f tau=%.4f)\n",out_path,M->n,kd,M->c,M->tau);
  rc=0;
done2:
  m->mem=prev;
  if(M){ mem_free(M); free(M); }
  free(c.logits); free(c.states); free(dev); free(tr);
done:
  for(i32 i=0;i<nex;i++) free(ex[i].ids);
  free(ex); free(text);
  return rc;
}

/* Evalúa un .jsonl (solo tokens del asistente): modelo solo vs modelo+memoria. */
int learn_eval(Model *m, const char *data_path, const char *mem_path, int max_examples){
  if(!m || !data_path || !m->tok || !m->hs.T) return -1;
  char *text=NULL; size_t tlen=0;
  if(os_read_file(data_path,&text,&tlen) || !tlen){ free(text); return -1; }
  if(model_set_ctx(m,512)){ free(text); return -1; }
  CorrMem *M=NULL;
  if(mem_path){
    M=malloc(sizeof *M);
    if(!M || mem_load(M,mem_path,m->c.dim,m->c.vocab)){ fprintf(stderr,"eval: cannot load %s\n",mem_path); free(M); free(text); return -1; }
  }
  CorrMem *prev=m->mem; m->mem=NULL;
  LCtx c; memset(&c,0,sizeof c); c.m=m; c.M=M; c.batched=1;
  c.logits=malloc((size_t)m->c.vocab*4); c.states=malloc((size_t)m->ctx*(size_t)m->c.dim*4);
  double nb=0, nm=0; long tok=0, ab=0, am=0; int nex=0;
  if(c.logits && c.states){
    char *line=text;
    while(line && *line && (max_examples<=0 || nex<max_examples)){
      char *nl=strchr(line,'\n'); if(nl) *nl=0;
      LearnEx e; memset(&e,0,sizeof e);
      if(*line && !example_from_json(m->tok,line,&e)){
        if(!ex_states(&c,&e)){
          nex++;
          for(i32 p=e.nc-1;p<e.len-1;p++){
            const i32 y=e.ids[p+1];
            lm_logits(&c,c.states+(size_t)p*m->c.dim);
            double pb=prob_of(c.logits,m->c.vocab,y); if(pb<1e-12) pb=1e-12;
            nb-=log(pb); if(argmax_f(c.logits,m->c.vocab)==y) ab++;
            if(M){ mem_mix(M,m->hs.hp,c.logits,NULL,0);
              double pm=prob_of(c.logits,m->c.vocab,y); if(pm<1e-12) pm=1e-12;
              nm-=log(pm); if(argmax_f(c.logits,m->c.vocab)==y) am++; }
            tok++;
          }
        }
        free(e.ids);
      }
      line=nl?nl+1:NULL;
    }
  }
  if(tok){
    printf("eval: %d examples, %ld tokens\n",nex,tok);
    printf("  model only : loss %.4f  ppl %.2f  top1 %.1f%%\n",nb/tok,exp(nb/tok),100.0*ab/tok);
    if(M) printf("  with memory: loss %.4f  ppl %.2f  top1 %.1f%%  (%d notes)\n",nm/tok,exp(nm/tok),100.0*am/tok,M->n);
  }
  m->mem=prev;
  if(M){ mem_free(M); free(M); }
  free(c.logits); free(c.states); free(text);
  return tok?0:-1;
}
