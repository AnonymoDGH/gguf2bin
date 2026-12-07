/* memory.c — memoria de correcciones (v5.2): aprender de un texto SIN gradientes.
 *
 * Lectura: el modelo recorre el texto una vez. En cada posición predice el
 * siguiente token; si acierta no se guarda nada, si falla se apunta
 *     (clave del estado, token correcto).
 * La clave son las primeras kd coordenadas de h' = T·h, la base de la criba
 * del head (headscreen.c): ahí la distancia euclídea entre dos estados es
 * proporcional a la distancia entre sus logits, o sea "dos estados están cerca
 * si predicen lo mismo".
 *
 * Uso: al generar se buscan los K apuntes más cercanos al estado actual y se
 * combinan con la predicción del modelo como evidencia bayesiana:
 *
 *     p(v) = ( c·p_modelo(v) + Σ_i w_i·[y_i = v] ) / ( c + Σ_i w_i )
 *     w_i  = peso_i · exp(−d_i² / τ)
 *
 * c es cuánto se confía en el modelo (en "apuntes equivalentes"). Sin apuntes
 * cercanos todos los w son ~0 y el modelo responde exactamente como antes.
 *
 * Repaso (auto-corrección): se relee con la memoria activa. Donde la mezcla
 * sigue fallando se refuerza el apunte que ya existía o, si el fallo lo causó
 * la propia memoria, se apunta una contra-corrección. Lo que ya sale bien no
 * ocupa sitio.
 */
#include "internal/g2b.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define MEM_MAGIC "G2BM"
#define MEM_VER 1u

void mem_free(CorrMem *M){
  if(!M) return;
  free(M->keys); free(M->kn); free(M->val); free(M->wt); free(M->dist); free(M->q);
  memset(M,0,sizeof *M);
}
int mem_init(CorrMem *M, i32 kd, i32 dim, i32 vocab){
  memset(M,0,sizeof *M);
  if(kd<8 || kd>dim || kd%8) return -1;
  M->kd=kd; M->dim=dim; M->vocab=vocab; M->c=8.f; M->tau=1.f; M->kscale=0.f;
  M->q=malloc((size_t)kd);
  return M->q?0:-1;
}
static int mem_reserve(CorrMem *M, i32 need){
  if(need<=M->cap) return 0;
  i32 cap=M->cap?M->cap:4096; while(cap<need) cap*=2;
  i8 *k=realloc(M->keys,(size_t)cap*(size_t)M->kd); if(!k) return -1; M->keys=k;
  i32 *n=realloc(M->kn,(size_t)cap*4); if(!n) return -1; M->kn=n;
  i32 *v=realloc(M->val,(size_t)cap*4); if(!v) return -1; M->val=v;
  u8 *w=realloc(M->wt,(size_t)cap); if(!w) return -1; M->wt=w;
  f32 *d=realloc(M->dist,(size_t)cap*4); if(!d) return -1; M->dist=d;
  M->cap=cap;
  return 0;
}
/* h'[:kd] (F32) → clave int8 con escala global; devuelve |k|². */
static i32 mem_quant(const CorrMem *M, const f32 *hp, i8 *k){
  i32 s=0;
  for(i32 j=0;j<M->kd;j++){
    f32 v=hp[j]*M->kscale; i32 q=(i32)lroundf(v>127.f?127.f:(v<-127.f?-127.f:v));
    k[j]=(i8)q; s+=q*q;
  }
  return s;
}
/* La escala se fija con las primeras claves: el mayor |coord| visto → ~100. */
void mem_fit_scale(CorrMem *M, const f32 *hp_rows, i32 n){
  f32 mx=0;
  for(i32 i=0;i<n;i++) for(i32 j=0;j<M->kd;j++){ f32 a=fabsf(hp_rows[(size_t)i*M->kd+j]); if(a>mx) mx=a; }
  M->kscale = mx>0 ? 100.f/mx : 1.f;
}
int mem_add(CorrMem *M, const f32 *hp, i32 y){
  if(M->kscale<=0.f || mem_reserve(M,M->n+1)) return -1;
  M->kn[M->n]=mem_quant(M,hp,M->keys+(size_t)M->n*M->kd);
  M->val[M->n]=y; M->wt[M->n]=MEM_WT_ONE; M->n++;
  return 0;
}
static inline i32 dot_i8(const i8 *a, const i8 *b, i32 n){
#if defined(__AVX2__)
  __m256i acc=_mm256_setzero_si256();
  for(i32 j=0;j+16<=n;j+=16){
    __m256i x=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(a+j)));
    __m256i y=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(b+j)));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(x,y));
  }
  __m128i s=_mm_add_epi32(_mm256_castsi256_si128(acc),_mm256_extracti128_si256(acc,1));
  s=_mm_add_epi32(s,_mm_srli_si128(s,8)); s=_mm_add_epi32(s,_mm_srli_si128(s,4));
  i32 r=_mm_cvtsi128_si32(s);
  for(i32 j=n&~15;j<n;j++) r+=(i32)a[j]*b[j];
  return r;
#else
  i32 r=0; for(i32 j=0;j<n;j++) r+=(i32)a[j]*b[j]; return r;
#endif
}
/* Los K apuntes más cercanos a hp (d² en unidades de h', orden ascendente). */
i32 mem_knn(CorrMem *M, const f32 *hp, MemHit *hit){
  if(!M->n) return 0;
  const i32 kd=M->kd, n=M->n;
  const i32 qn=mem_quant(M,hp,M->q);
  const i8 *q=M->q; const f32 inv=1.f/(M->kscale*M->kscale);
  #pragma omp parallel for schedule(static) if(n>16384)
  for(i32 i=0;i<n;i++)
    M->dist[i]=(f32)(qn+M->kn[i]-2*dot_i8(M->keys+(size_t)i*kd,q,kd))*inv;
  i32 nk=0;
  for(i32 i=0;i<n;i++){
    f32 d=M->dist[i];
    if(nk==MEM_K && d>=hit[nk-1].d2) continue;
    i32 j=nk<MEM_K?nk++:MEM_K-1;
    while(j>0 && hit[j-1].d2>d){ hit[j]=hit[j-1]; j--; }
    hit[j].d2=d; hit[j].idx=i;
  }
  return nk;
}
/* Mezcla en sitio: logits del modelo → logits de la mezcla (salvo constante).
 * Devuelve cuánta evidencia aportó la memoria (Σw); 0 = modelo intacto. */
f32 mem_mix(CorrMem *M, const f32 *hp, f32 *logits, const MemHit *hit_in, i32 nk_in){
  MemHit local[MEM_K]; const MemHit *hit=hit_in; i32 nk=nk_in;
  if(!hit){ nk=mem_knn(M,hp,local); hit=local; }
  f32 w[MEM_K], sw=0.f;
  for(i32 k=0;k<nk;k++){
    w[k]=(f32)M->wt[hit[k].idx]*(1.f/MEM_WT_ONE)*expf(-hit[k].d2/M->tau);
    sw+=w[k];
  }
  if(!(sw>1e-6f)) return 0.f;
  /* logZ del modelo; los tokens sin evidencia conservan su logit (la mezcla
   * solo los escala por la constante c/(c+Σw), que no cambia el softmax). */
  f32 mx=logits[0];
  for(i32 v=1;v<M->vocab;v++) if(logits[v]>mx) mx=logits[v];
  double z=0.0;
  for(i32 v=0;v<M->vocab;v++){ f32 t=logits[v]-mx; if(t>-30.f) z+=exp((double)t); }
  const f32 logZ=mx+(f32)log(z);
  for(i32 k=0;k<nk;k++){
    if(w[k]<=0.f) continue;
    const i32 v=M->val[hit[k].idx];
    f32 sv=w[k];                              /* evidencia total del token v */
    for(i32 k2=k+1;k2<nk;k2++) if(M->val[hit[k2].idx]==v){ sv+=w[k2]; w[k2]=0.f; }
    const f32 pv=expf(logits[v]-logZ);
    logits[v]=logZ+logf(pv+sv/M->c);
  }
  return sw;
}

/* ── archivo G2BM (little-endian): cabecera + arrays ── */
int mem_save(const CorrMem *M, const char *path){
  FILE *f=fopen(path,"wb"); if(!f) return -1;
  u32 ver=MEM_VER; int ok=1;
  ok&=fwrite(MEM_MAGIC,1,4,f)==4; ok&=fwrite(&ver,4,1,f)==1;
  ok&=fwrite(&M->kd,4,1,f)==1; ok&=fwrite(&M->n,4,1,f)==1;
  ok&=fwrite(&M->dim,4,1,f)==1; ok&=fwrite(&M->vocab,4,1,f)==1;
  ok&=fwrite(&M->c,4,1,f)==1; ok&=fwrite(&M->tau,4,1,f)==1; ok&=fwrite(&M->kscale,4,1,f)==1;
  if(M->n){
    ok&=fwrite(M->keys,(size_t)M->kd,(size_t)M->n,f)==(size_t)M->n;
    ok&=fwrite(M->val,4,(size_t)M->n,f)==(size_t)M->n;
    ok&=fwrite(M->wt,1,(size_t)M->n,f)==(size_t)M->n;
  }
  if(fclose(f)) ok=0;
  return ok?0:-1;
}
int mem_load(CorrMem *M, const char *path, i32 dim, i32 vocab){
  memset(M,0,sizeof *M);
  FILE *f=fopen(path,"rb"); if(!f) return -1;
  char mg[4]; u32 ver=0; i32 kd=0,n=0,fd=0,fv=0; f32 c=0,tau=0,ks=0;
  if(fread(mg,1,4,f)!=4 || memcmp(mg,MEM_MAGIC,4) || fread(&ver,4,1,f)!=1 || ver!=MEM_VER
     || fread(&kd,4,1,f)!=1 || fread(&n,4,1,f)!=1 || fread(&fd,4,1,f)!=1 || fread(&fv,4,1,f)!=1
     || fread(&c,4,1,f)!=1 || fread(&tau,4,1,f)!=1 || fread(&ks,4,1,f)!=1){ fclose(f); return -1; }
  /* la memoria solo vale para el modelo (y la rotación) con que se aprendió */
  if(fd!=dim || fv!=vocab || n<0 || n>(1<<26) || !(c>0.f) || !(tau>0.f) || !(ks>0.f)
     || mem_init(M,kd,dim,vocab)){ fclose(f); return -1; }
  M->c=c; M->tau=tau; M->kscale=ks;
  if(n){
    if(mem_reserve(M,n) || fread(M->keys,(size_t)kd,(size_t)n,f)!=(size_t)n
       || fread(M->val,4,(size_t)n,f)!=(size_t)n || fread(M->wt,1,(size_t)n,f)!=(size_t)n){
      fclose(f); mem_free(M); return -1;
    }
    for(i32 i=0;i<n;i++){
      if(M->val[i]<0 || M->val[i]>=vocab){ fclose(f); mem_free(M); return -1; }
      M->kn[i]=dot_i8(M->keys+(size_t)i*kd,M->keys+(size_t)i*kd,kd);
    }
  }
  M->n=n;
  fclose(f);
  return 0;
}
