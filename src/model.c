#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE
/* model.c — carga/libera G2BX, geometría, RAM, calibración, synth (split de l5, Fase 3) */
#include "internal/g2b.h"
#include "internal/g2bx_io.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <sys/stat.h> /* load_gguf: cache por mtime */

u8 *slot_ptr(Model *m, Slot *s){
  if(!m||!s||!m->data) return NULL;
  if((u64)s->off>(u64)m->data_size || (u64)s->nbytes>(u64)m->data_size-(u64)s->off) return NULL;
  return m->data+s->off;
}

Slot *slot_get(Model *m, u8 role, i32 layer){
  if(layer<0) return m->ix_global[role];
  if(layer>=m->c.n_layers) return NULL;
  return m->ix_layer[layer][role];
}

static void build_index(Model *m){
  m->ix_global=calloc(R_COUNT,sizeof(Slot*));
  m->ix_layer=calloc((size_t)m->c.n_layers,sizeof(Slot**));
  for(i32 L=0;L<m->c.n_layers;L++) m->ix_layer[L]=calloc(R_COUNT,sizeof(Slot*));
  for(u32 i=0;i<m->n_slots;i++){
    Slot *s=&m->slots[i];
    if(s->role>=R_COUNT) continue;
    if(s->layer==0xFFFF) m->ix_global[s->role]=s;
    else if(s->layer<m->c.n_layers) m->ix_layer[s->layer][s->role]=s;
  }
}

/* Elementos que el forward leerá de un slot (ne) y longitud de fila (rl, debe
 * ser múltiplo del bloque del tipo). 0 = rol no leído en esta arch/capa. */
static int slot_need(const Model *m, const Slot *s, u64 *ne, u64 *rl){
  const ModelCfg *c=&m->c;
  u64 dim=(u64)c->dim, hid=(u64)c->hidden_dim, hd=(u64)c->head_dim, voc=(u64)c->vocab;
  u64 nq=(u64)c->n_heads*hd, nkv=(u64)c->n_kv_heads*hd;
  int glob=(s->layer==0xFFFF);
  int L=glob?-1:(int)s->layer;
  /* capa de atención: densos siempre; LFM2 si tiene Q; qwen35 cada fa_interval */
  int attn=1;
  if(!glob && m->arch==ARCH_LFM2) attn=m->ix_layer[L][R_ATTN_Q]!=NULL;
  if(!glob && m->arch==ARCH_QWEN35) attn=((L+1)%c->fa_interval)==0;
  u64 inner=(u64)c->ssm_inner, nv=(u64)c->ssm_dt_rank;
  u64 conv_dim=inner+2u*(u64)c->ssm_n_group*(u64)c->ssm_d_state;
  *rl=dim;
  switch(s->role){
    case R_TOK_EMBD: case R_OUTPUT: if(!glob) return 0; *ne=voc*dim; return 1;
    case R_OUT_NORM: case R_EMBD_NORM: if(!glob) return 0; *ne=dim; return 1;
    case R_ATTN_NORM: case R_FFN_NORM: if(glob) return 0; *ne=dim; return 1;
    case R_FFN_GATE: case R_FFN_UP: if(glob) return 0; *ne=hid*dim; return 1;
    case R_FFN_DOWN: if(glob) return 0; *ne=dim*hid; *rl=hid; return 1;
  }
  if(glob) return 0;
  if(attn){
    switch(s->role){
      case R_ATTN_Q: *ne=(m->arch==ARCH_QWEN35?2u:1u)*nq*dim; return 1;
      case R_ATTN_K: case R_ATTN_V: *ne=nkv*dim; return 1;
      case R_ATTN_O: *ne=dim*nq; *rl=nq; return 1;
      case R_ATTN_Q_NORM: case R_ATTN_K_NORM: *ne=hd; *rl=hd; return 1;
      case R_ATTN_Q_BIAS: if(m->arch==ARCH_QWEN35) return 0; *ne=nq; *rl=nq; return 1;
      case R_ATTN_K_BIAS: case R_ATTN_V_BIAS: if(m->arch==ARCH_QWEN35) return 0; *ne=nkv; *rl=nkv; return 1;
    }
    return 0;
  }
  if(m->arch==ARCH_LFM2){
    switch(s->role){
      case R_CONV_IN: *ne=3u*dim*dim; return 1;
      case R_CONV_OUT: *ne=dim*dim; return 1;
      case R_CONV_W: *ne=3u*dim; *rl=3u*dim; return 1;
    }
    return 0;
  }
  if(m->arch==ARCH_QWEN35){
    switch(s->role){
      case R_ATTN_QKV: *ne=conv_dim*dim; return 1;
      case R_ATTN_GATE: *ne=inner*dim; return 1;
      case R_SSM_ALPHA: case R_SSM_BETA: *ne=nv*dim; return 1;
      case R_SSM_A: case R_SSM_DT: *ne=nv; *rl=nv; return 1;
      case R_SSM_NORM: *ne=inner/nv; *rl=inner/nv; return 1;
      case R_SSM_OUT: *ne=dim*inner; *rl=inner; return 1;
      case R_SSM_CONV: *ne=conv_dim*(u64)c->ssm_d_conv; *rl=*ne; return 1;
    }
  }
  return 0;
}
/* Un .g2bx no confiable (la app Android descarga de URLs arbitrarias) no debe
 * poder hacer leer al forward fuera de su slot: nbytes >= lo que se leerá. */
static int validate_slots(const Model *m){
  for(u32 i=0;i<m->n_slots;i++){
    const Slot *s=&m->slots[i];
    if(s->role>=R_COUNT) continue;
    if(s->layer!=0xFFFF && s->layer>=m->c.n_layers) continue;
    if(s->off%4){ /* layout ALIGN64; kernels leen u16/f32 alineados */
      fprintf(stderr,"model: slot %u misaligned offset %llu\n",i,(unsigned long long)s->off);
      return -1;
    }
    u64 ne=0, rl=0;
    if(!slot_need(m,s,&ne,&rl)) continue;
    u64 bs=ggml_block_size(s->type);
    if(!rl || rl%bs || ne%rl){
      fprintf(stderr,"model: slot %u (role %u L%u type %u): row %llu not a multiple of block %llu\n",
        i,s->role,s->layer,s->type,(unsigned long long)rl,(unsigned long long)bs);
      return -1;
    }
    if(s->role==R_SSM_CONV && s->type!=T_F32){ /* forward_hybrid lo lee como f32 crudo */
      fprintf(stderr,"model: slot %u ssm_conv1d must be F32 (type %u)\n",i,s->type); return -1;
    }
    u64 need=(ne/bs)*ggml_type_bytes(s->type);
    if((u64)s->nbytes<need){
      fprintf(stderr,"model: slot %u (role %u L%u) has %u bytes, geometry needs %llu\n",
        i,s->role,s->layer,s->nbytes,(unsigned long long)need);
      return -1;
    }
  }
  return 0;
}

/* Criba del head: si el archivo trae los tres slots R_HEAD_*, validarlos contra
 * la geometría y activarla. Slots a medias o incoherentes → archivo rechazado. */
static int head_screen_attach(Model *m){
  Slot *sr=m->ix_global[R_HEAD_ROT], *ss=m->ix_global[R_HEAD_SCR], *st=m->ix_global[R_HEAD_TAIL];
  if(!sr && !ss && !st) return 0;
  const u64 dim=(u64)m->c.dim, voc=(u64)m->c.vocab;
  if(!sr || !ss || !st){ fprintf(stderr,"model: head-screen slots incomplete\n"); return -1; }
  if(sr->type!=T_F32 || (u64)sr->nbytes<dim*dim*4u
     || (ss->type!=T_Q4_0 && ss->type!=T_Q8_0) || st->type!=ss->type){
    fprintf(stderr,"model: head-screen slot types/sizes invalid\n"); return -1;
  }
  const u64 bb=ggml_type_bytes(ss->type);            /* bytes por bloque de 32 */
  if((u64)ss->nbytes%voc || ((u64)ss->nbytes/voc)%bb){
    fprintf(stderr,"model: head-screen screen slot is not vocab x r\n"); return -1;
  }
  const u64 r=((u64)ss->nbytes/voc)/bb*32u;
  if(r<32u || r>=dim || (dim-r)%32u || (u64)st->nbytes<voc*((dim-r)/32u)*bb){
    fprintf(stderr,"model: head-screen geometry invalid (r=%llu dim=%llu)\n",
      (unsigned long long)r,(unsigned long long)dim);
    return -1;
  }
  if(!slot_ptr(m,sr) || !slot_ptr(m,ss) || !slot_ptr(m,st)) return -1;
  if(hs_init(&m->hs,m->c.dim,m->c.vocab,(i32)r,(const f32*)slot_ptr(m,sr),
             slot_ptr(m,ss),ss->type,slot_ptr(m,st),st->type,HS_NCAND_DEFAULT)){
    fprintf(stderr,"model: OOM in head-screen buffers\n"); return -1;
  }
  m->hs_on=1;
  return 0;
}
int model_load_memory(Model *m, const char *path){
  if(!m || !path) return -1;
  if(!m->hs.T){ fprintf(stderr,"memory: needs a model packed with --fast-head\n"); return -1; }
  CorrMem *M=malloc(sizeof *M);
  if(!M) return -1;
  if(mem_load(M,path,m->c.dim,m->c.vocab)){
    fprintf(stderr,"memory: cannot load %s (missing, corrupt or learned with another model)\n",path);
    free(M); return -1;
  }
  if(m->mem){ mem_free(m->mem); free(m->mem); }
  m->mem=M;
  fprintf(stderr,"memory: %d notes loaded from %s (c=%.1f tau=%.4f)\n",M->n,path,M->c,M->tau);
  return 0;
}
int model_set_head_cand(Model *m, i32 ncand){
  if(!m || !m->hs.T) return -1;              /* el modelo no trae criba */
  if(ncand<0){ m->hs_on=0; return 0; }
  if(ncand==0) ncand=HS_NCAND_DEFAULT;
  HeadScreen h;
  if(hs_init(&h,m->hs.dim,m->hs.vocab,m->hs.r,m->hs.T,m->hs.ws,m->hs.ts,m->hs.wt,m->hs.tt,ncand)) return -1;
  hs_free(&m->hs); m->hs=h; m->hs_on=1;
  return 0;
}

/* KV cache en Q8_0 (34 B / 32 elems) vs F32 (128 B / 32 elems): ~3.76x menos RAM */
/* Ajusta el contexto efectivo (y el modo de KV cache) del runtime. */
int model_set_ctx(Model *m, i32 ctx){
  if(!m || m->c.n_layers<=0 || m->c.n_heads<=0) return -1;
  if(ctx<=0) ctx=256;
  if(m->c.seq_len>0 && ctx>m->c.seq_len) ctx=m->c.seq_len;
  free_rt(m);
  m->ctx=ctx;
  if(alloc_rt(m,ctx)){ free_rt(m); m->ctx=0; return -1; }
  return 0;
}

/* Estimación de RAM residente del runtime (excluye pesos: mmap→page cache evictable). */
static u64 est_for(Model *m, i32 ctx, int q8){
  ModelCfg *c=&m->c;
  i32 nkv=c->n_kv_heads*c->head_dim;
  i32 nl=kv_nlayers(m);
  /* K y V: dos cachés */
  u64 kv = q8 ? 2u*(size_t)nl*ctx*kv_q8_rowsize(nkv)
              : 2u*(size_t)nl*ctx*(size_t)nkv*4u;
  i32 dim=c->dim, hid=c->hidden_dim;
  i32 maxn=dim>hid?dim:hid; if(c->vocab>maxn) maxn=c->vocab;
  u64 nbuf=(u64)dim*3u+(u64)hid*2u+(u64)c->n_heads*c->head_dim+(u64)nkv*2u+(u64)c->n_heads*ctx+(u64)maxn;
  u64 buf=nbuf*4u;
  /* prefill batcheado */
  if(m->pf_B>0)
    buf += (u64)m->pf_B*(u64)(dim+dim+hid*2+c->n_heads*c->head_dim+nkv*2+c->n_heads*ctx)*4u;
  u64 tok=0; Tokenizer *t=m->tok;
  if(t) tok=(u64)(t->n+(size_t)t->nmerges)*48u + ((size_t)1u<<19)*(8u+4u)*2u;
  return kv+buf+tok;
}
u64 model_est_ram(Model *m){
  if(!m || m->c.n_layers<=0) return 0;
  i32 ctx=m->ctx>0?m->ctx:m->c.seq_len;
  return est_for(m, ctx, kv_is_q8(m));
}
/* Estimación de RAM a partir de solo la cfg (g2b_info: header escaneado, sin
 * cargar el modelo). Misma fórmula que est_for; mantener ambas sincronizadas. */
u64 model_est_ram_cfg(const ModelCfg *c, int fa_interval, int kv_q8, int ctx,
                      int pf_B, u64 tok_bytes){
  if(!c || c->n_layers<=0) return 0;
  i32 nkv=c->n_kv_heads*c->head_dim;
  i32 nl = fa_interval>0 ? (c->n_layers+fa_interval-1)/fa_interval : c->n_layers;
  size_t qr=((size_t)nkv+31u)/32u*34u;
  u64 kv = kv_q8 ? 2u*(u64)nl*(u64)ctx*qr
                 : 2u*(u64)nl*(u64)ctx*(u64)nkv*4u;
  i32 dim=c->dim, hid=c->hidden_dim;
  i32 maxn=dim>hid?dim:hid; if(c->vocab>maxn) maxn=c->vocab;
  u64 nbuf=(u64)dim*3u+(u64)hid*2u+(u64)c->n_heads*c->head_dim+(u64)nkv*2u+(u64)c->n_heads*(u64)ctx+(u64)maxn;
  u64 buf=nbuf*4u;
  if(pf_B>0)
    buf += (u64)pf_B*(u64)(dim+dim+hid*2+c->n_heads*c->head_dim+nkv*2+c->n_heads*ctx)*4u;
  return kv+buf+tok_bytes;
}
/* Tamaño de la KV cache (K+V) para un modo dado. */
u64 model_kv_bytes(Model *m, int q8){
  if(!m || m->c.n_layers<=0) return 0;
  i32 nkv=m->c.n_kv_heads*m->c.head_dim;
  i32 ctx=m->c.seq_len;
  if(q8) return 2u*(size_t)m->c.n_layers*ctx*kv_q8_rowsize(nkv);
  return  2u*(size_t)m->c.n_layers*ctx*(size_t)nkv*4u;
}
void model_ram_report(Model *m){
  if(!m) return;
  u64 rt=model_est_ram(m);
  u64 kv=model_kv_bytes(m,kv_is_q8(m));
  fprintf(stderr,
    "ram: pesos=%llu MB (%s; paginas reclamables) | runtime=%llu MB "
    "= KV(%s,ctx=%d)%s + buffers + tokenizer\n",
    (unsigned long long)(m->data_size>>20), m->use_mmap?"mmap":"memcpy",
    (unsigned long long)(rt>>20), kv_is_q8(m)?"Q8_0":"F32", m->ctx,
    m->use_swap?" (file-backed)":"");
  if(kv > ((u64)1<<30) && !kv_is_q8(m))
    fprintf(stderr,"ram: warning: F32 KV uses ~%llu MB; try --q8-kv or --swap <path>\n",
      (unsigned long long)(kv>>20));
}

/* Encaja el modelo en un presupuesto de RAM: primero KV→Q8_0, luego baja ctx. */
int model_auto_budget(Model *m, u64 max_ram){
  if(!m || !max_ram || m->c.n_layers<=0) return -1;
  int q8=kv_is_q8(m);
  i32 ctx=m->c.seq_len>0?m->c.seq_len:2048;
  if(!q8 && est_for(m,ctx,0)>max_ram){ q8=1; m->flags|=F_KV_Q8; }
  while(ctx>256 && est_for(m,ctx,q8)>max_ram) ctx/=2;
  if(est_for(m,ctx,q8)>max_ram)
    fprintf(stderr,"model: warning: even with Q8 KV and ctx=%d it does not fit in %llu MB (uses %llu MB)\n",
      ctx,(unsigned long long)(max_ram>>20),(unsigned long long)(est_for(m,ctx,q8)>>20));
  return model_set_ctx(m,ctx);
}

static void model_unmap(Model *m){
  if(!m || !m->data) return;
  if(m->use_mmap){
    os_unmap(&m->wmap);
    m->data=NULL; m->own_data=0; m->use_mmap=0;
  } else if(m->own_data){
    free(m->data); m->data=NULL; m->own_data=0;
  }
}

/* Load G2BX: prefer mmap of weight blob when possible; fallback to malloc+fread. */
static int load_header_body(FILE *f, Model *m, const char *path){
  G2bxHeader h;
  int hrc=g2bx_read_header(f,&h);
  if(hrc==-2){ fprintf(stderr,"model: unsupported G2BX version %u\n",h.ver); return -1; }
  if(hrc==-3){ fprintf(stderr,"model: checksum mismatch (file corrupt or truncated)\n"); g2bx_header_free(&h); return -1; }
  if(hrc){ fprintf(stderr,"model: not G2BX\n"); g2bx_header_free(&h); return -1; }
  m->arch=h.arch; m->flags=h.flags; m->c=h.cfg;
  m->n_slots=h.n_slots; m->slots=h.slots; /* adopta el array */
  i64 header_end=(i64)h.data_start;
  u64 file_size=h.file_size;
  memset(&h,0,sizeof h);

  u64 max_end=0;
  for(u32 i=0;i<m->n_slots;i++){
    u64 off=m->slots[i].off, nb=m->slots[i].nbytes;
    if(nb && off>UINT64_MAX-nb){ fprintf(stderr,"model: slot %u overflow\n",i); return -1; }
    u64 e=off+nb;
    if(e>max_end) max_end=e;
  }
  if(max_end>UINT64_MAX-63){ fprintf(stderr,"model: slot offsets overflow\n"); return -1; }
  u64 aligned_end=ALIGN64(max_end);
  m->data_size=(size_t)aligned_end;

  if(header_end < 0) return -1;
  /* sin esto, header_end+data_size puede envolver y "caber" en el mmap */
  if((u64)m->data_size!=aligned_end || aligned_end>(u64)SIZE_MAX-(u64)header_end){
    fprintf(stderr,"model: weight blob too large\n"); return -1;
  }
  if((u64)header_end+aligned_end>file_size){ /* ni mmap ni malloc+fread pueden cubrirlo */
    fprintf(stderr,"model: truncated (blob ends past EOF)\n"); return -1;
  }

  int used_mmap = 0;
  { /* blob de pesos por mmap (page cache evictable); fallback malloc+fread */
    OsMap om; os_map_init(&om);
    if(os_map_ro(path,&om)==0){
      if((size_t)header_end + m->data_size <= om.size){
        m->wmap=om;
        m->data=(u8*)om.view + (size_t)header_end;
        m->own_data=0; m->use_mmap=1; used_mmap=1;
        /* tokenizer starts after weight blob */
        os_fseek(f, header_end + (i64)m->data_size, SEEK_SET);
      } else os_unmap(&om);
    }
  }

  if(!used_mmap){
    m->use_mmap=0;
    m->data=malloc(m->data_size);
    m->own_data=1;
    /* g2bx_read_header deja el cursor indefinido (en v3, al final por el CRC) */
    if(!m->data || os_fseek(f,header_end,SEEK_SET)
       || fread(m->data,1,m->data_size,f)!=m->data_size){
      fprintf(stderr,"model: truncated\n"); return -1;
    }
  }

  if(m->c.seq_len<=0) m->c.seq_len=2048;

  /* validación de geometría: sin esto, GQA y KV Q8 leen fuera de rango en silencio */
  if(m->c.n_heads<=0 || m->c.dim<=0 || m->c.vocab<=0 || m->c.n_layers<=0
     || m->c.n_layers>1024 || m->c.hidden_dim<=0){
    fprintf(stderr,"model: invalid geometry (heads=%d dim=%d vocab=%d L=%d hid=%d)\n",
      m->c.n_heads,m->c.dim,m->c.vocab,m->c.n_layers,m->c.hidden_dim);
    return -1;
  }
  if(m->c.n_kv_heads<=0) m->c.n_kv_heads=m->c.n_heads;
  if(m->c.n_kv_heads<=0 || m->c.n_heads % m->c.n_kv_heads){
    fprintf(stderr,"model: n_heads=%d not divisible by n_kv_heads=%d - invalid GQA\n",
      m->c.n_heads,m->c.n_kv_heads);
    return -1;
  }
  if(m->c.head_dim<=0) m->c.head_dim=m->c.dim/m->c.n_heads;
  if(m->c.head_dim<=0){ fprintf(stderr,"model: invalid head_dim\n"); return -1; }
  /* Topes de cordura: los forwards hacen aritmética i32 (dim*3, hid*2,
   * n_heads*ctx...). Sin ellos una cfg maliciosa desborda y reserva de menos. */
  if(m->c.dim>(1<<16) || m->c.hidden_dim>(1<<20) || m->c.n_heads>1024
     || m->c.n_kv_heads>1024 || m->c.head_dim>1024 || m->c.vocab>(1<<22)
     || m->c.seq_len>(1<<20)
     || (m->arch==ARCH_QWEN35 && (m->c.ssm_inner>(1<<20) || m->c.ssm_d_state>4096
         || m->c.ssm_n_group>1024 || m->c.ssm_d_conv>64))){
    fprintf(stderr,"model: geometry out of supported range (dim=%d hid=%d heads=%d hd=%d vocab=%d ctx=%d)\n",
      m->c.dim,m->c.hidden_dim,m->c.n_heads,m->c.head_dim,m->c.vocab,m->c.seq_len);
    return -1;
  }
  if(m->c.head_dim % 32){
    m->no_kv_q8=1; /* el slice por head no cae en bloque Q8 */
    fprintf(stderr,"model: head_dim=%d not a multiple of 32 - forcing F32 KV cache\n",m->c.head_dim);
  }
  if(m->arch==ARCH_QWEN35){
    if(m->c.fa_interval<=0){ /* forward_hybrid hace (L+1)%fa_interval */
      fprintf(stderr,"model: qwen35 fa_interval=%d invalido\n",m->c.fa_interval); return -1;
    }
    /* los arrays beta_v/g_v/dtb/av del forward son f32[HY_NV_MAX] en stack */
    if(m->c.ssm_inner<=0 || m->c.ssm_d_state<=0 || m->c.ssm_n_group<=0 || m->c.ssm_d_conv<2){
      fprintf(stderr,"model: qwen35 ssm params invalid (inner=%d d_state=%d groups=%d d_conv=%d)\n",
        m->c.ssm_inner,m->c.ssm_d_state,m->c.ssm_n_group,m->c.ssm_d_conv);
      return -1;
    }
    if(m->c.ssm_dt_rank>HY_NV_MAX || m->c.ssm_dt_rank<=0){
      fprintf(stderr,"model: qwen35 ssm_dt_rank=%d fuera de rango [1..%d]\n",
        m->c.ssm_dt_rank,HY_NV_MAX);
      return -1;
    }
    if((i64)m->c.n_heads*m->c.head_dim > 2*(i64)m->c.ssm_inner){
      /* forward_hybrid escribe Q (nq) sobre z|gdno (2*inner) */
      fprintf(stderr,"model: qwen35 n_heads*head_dim=%d > 2*ssm_inner=%d (no soportado)\n",
        m->c.n_heads*m->c.head_dim,2*m->c.ssm_inner);
      return -1;
    }
    if(m->c.ssm_inner % m->c.ssm_dt_rank){
      fprintf(stderr,"model: qwen35 ssm_inner=%d no divisible por dt_rank=%d\n",
        m->c.ssm_inner,m->c.ssm_dt_rank);
      return -1;
    }
  }

  build_index(m);
  if(!m->ix_global || !m->ix_layer){ fprintf(stderr,"model: OOM in slot index\n"); return -1; }
  for(i32 L=0;L<m->c.n_layers;L++) if(!m->ix_layer[L]){ fprintf(stderr,"model: OOM in slot index\n"); return -1; }
  if(validate_slots(m)) return -1;
  if(head_screen_attach(m)) return -1;
  if(model_set_ctx(m, m->c.seq_len)){
    fprintf(stderr,"model: OOM in runtime buffers\n"); return -1;
  }
  m->tok=NULL;
  Tokenizer *tk=malloc(sizeof(Tokenizer));
  if(tk && tok_read_section(f,tk)==0) m->tok=tk;
  else { free(tk); m->tok=NULL; }
  return 0;
}

int model_load_g2bx(const char *path, Model *m){
  memset(m,0,sizeof *m);
  os_map_init(&m->wmap);
  os_map_init(&m->swapmap);
  FILE *f=fopen(path,"rb");
  if(!f){ fprintf(stderr,"model: cannot open %s\n",path); return -1; }
  int rc=load_header_body(f,m,path);
  fclose(f);
  if(rc){ model_free(m); return -1; }
  m->src_path=strdup(path);
  if(!m->src_path){ model_free(m); return -1; }
  fprintf(stderr,"model: G2BX arch=%u dim=%d L=%d hd=%d vocab=%d flags=0x%02x mmap=%s\n",
    m->arch,m->c.dim,m->c.n_layers,m->c.head_dim,m->c.vocab,m->flags,
    m->use_mmap?"yes":"no");
  if(m->hs_on)
    fprintf(stderr,"model: head screening on (r=%d of %d columns, %d candidates)\n",
      m->hs.r,m->c.dim,m->hs.ncand);
  return 0;
}

int model_load_gguf(const char *path, Model *m){
  char cache[1024];
  snprintf(cache,sizeof cache,"%s.g2bx",path);
  struct stat ss, sc;
  int fresh=(stat(path,&ss)==0 && stat(cache,&sc)==0 && sc.st_mtime>=ss.st_mtime);
  if(!fresh){ if(g2bx_pack(path,cache)) return -1; }
  return model_load_g2bx(cache,m);
}

void model_free(Model *m){
  if(!m) return;
  if(m->ix_layer){
    for(i32 L=0;L<m->c.n_layers;L++) free(m->ix_layer[L]);
    free(m->ix_layer);
  }
  free(m->ix_global);
  free(m->slots);
  model_unmap(m);
  free_rt(m);
  if(m->lora_r){
   for(int L=0; L<m->c.n_layers; L++){ free(m->loraA_q[L]); free(m->loraB_q[L]); free(m->loraA_v[L]); free(m->loraB_v[L]); free(m->loraA_gate[L]); free(m->loraB_gate[L]); free(m->loraM_q[L]); free(m->loraM_v[L]); free(m->loraM_gate[L]); free(m->galore_m[L]); free(m->galore_v[L]); }
   free(m->loraA_q); free(m->loraB_q); free(m->loraA_v); free(m->loraB_v); free(m->loraA_gate); free(m->loraB_gate); free(m->loraM_q); free(m->loraM_v); free(m->loraM_gate); free(m->galore_m); free(m->galore_v);
  }
  free(m->skip_layer); m->skip_layer=NULL;
  hs_free(&m->hs); m->hs_on=0;
  if(m->mem){ mem_free(m->mem); free(m->mem); m->mem=NULL; }
  free(m->swap_path); m->swap_path=NULL;
  free(m->src_path); m->src_path=NULL;
  if(m->tok){ tok_free(m->tok); free(m->tok); m->tok=NULL; }
  memset(m,0,sizeof *m);
  os_map_init(&m->wmap);
  os_map_init(&m->swapmap);
}

/* ── Calibración para poda estructurada ── */
int model_collect_stats(Model *m, const i32 *toks, i32 n){
  if(!m || !toks || n<=0) return -1;
  if(!m->ffn_stats)
    m->ffn_stats=calloc((size_t)m->c.n_layers*(size_t)m->c.hidden_dim,sizeof(f32));
  if(!m->ffn_stats) return -1;
  m->collect_stats=1;
  i32 pos=0;
  while(pos<n){
    i32 pb=m->pf_B>0?m->pf_B:8;
    i32 chunk=n-pos; if(chunk>pb) chunk=pb;
    if(model_prefill(m,toks+pos,chunk,pos,NULL))
      for(i32 j=0;j<chunk;j++)
        model_forward_ex(m,toks[pos+j],pos+j,NULL,0);
    pos+=chunk;
  }
  m->collect_stats=0;
  return 0;
}
void model_free_stats(Model *m){
  free(m->ffn_stats); m->ffn_stats=NULL; m->collect_stats=0;
  free(m->imat); m->imat=NULL; m->imat_ntok=0;
}
/* imatrix: E[x²] de la entrada de cada matmul. Solo por el prefill batcheado
 * (arquitecturas densas); devuelve 1 si la arquitectura no lo admite. */
int model_collect_imatrix(Model *m, const i32 *toks, i32 n){
  if(!m || !toks || n<=0) return -1;
  const i32 nq=m->c.n_heads*m->c.head_dim;
  if(!m->imat){
    m->imat=calloc((size_t)m->c.n_layers*(size_t)imat_stride(m->c.dim,nq,m->c.hidden_dim),sizeof(double));
    if(!m->imat) return -1;
    m->imat_ntok=0;
  }
  i32 pos=0;
  while(pos<n){
    i32 pb=m->pf_B>0?m->pf_B:8, chunk=n-pos; if(chunk>pb) chunk=pb;
    int rc=model_prefill(m,toks+pos,chunk,pos,NULL);
    if(rc) return rc;
    pos+=chunk;
  }
  return 0;
}

/* ── ShortGPT: Block Influence = 1 - cos(entrada, salida) por bloque ── */
int model_autodrop(Model *m, const i32 *toks, i32 n, int ndrop){
  if(!m || !toks || n<8 || ndrop<=0) return -1;
  i32 nl=m->c.n_layers, dim=m->c.dim;
  free(m->skip_layer);
  m->skip_layer=calloc((size_t)nl,1);
  m->bi_pre=(f32*)malloc((size_t)nl*(size_t)dim*sizeof(f32));
  m->bi_dot=calloc((size_t)nl,sizeof(f32));
  m->bi_n2=calloc((size_t)nl,sizeof(f32));
  m->bi_n2p=calloc((size_t)nl,sizeof(f32));
  if(!m->skip_layer||!m->bi_pre||!m->bi_dot||!m->bi_n2||!m->bi_n2p) return -1;
  m->collect_bi=1;
  for(i32 p=0;p<n;p++) model_forward_ex(m,toks[p],p,NULL,0);
  m->collect_bi=0;
  typedef struct { f32 bi; i32 L; } BIS;
  BIS *bis=malloc((size_t)nl*sizeof(BIS));
  for(i32 L=0;L<nl;L++){
    f32 cosv = (m->bi_n2p[L]>0 && m->bi_n2[L]>0)?
      m->bi_dot[L]/sqrtf(m->bi_n2p[L]*m->bi_n2[L]) : 1.f;
    bis[L].bi=1.f-cosv; bis[L].L=L;
  }
  for(int a=0;a+1<nl;a++){ int b=a;
    for(int c2=a+1;c2<nl;c2++) if(bis[c2].bi<bis[b].bi) b=c2;
    if(b!=a){ BIS t=bis[a]; bis[a]=bis[b]; bis[b]=t; } }
  fprintf(stderr,"drop: Block Influence:");
  for(i32 L=0;L<nl;L++) fprintf(stderr," %d:%.3f",bis[L].L,(double)bis[L].bi);
  fprintf(stderr,"\n");
  for(int k=0;k<ndrop && k<nl;k++){
    m->skip_layer[bis[k].L]=1;
    fprintf(stderr,"drop: skipping block %d (BI=%.4f)\n",bis[k].L,(double)bis[k].bi);
  }
  free(bis);
  free(m->bi_pre); free(m->bi_dot); free(m->bi_n2); free(m->bi_n2p);
  m->bi_pre=m->bi_dot=m->bi_n2=m->bi_n2p=NULL;
  return 0;
}

static void pack_q4_0_const(u8 *dst, i32 n, f32 scale){
  i32 nb=n/32; u16 sh;
  union { f32 f; u32 u; } u; u.f=scale;
  u32 sign=(u.u>>16)&0x8000;
  i32 exp=((u.u>>23)&0xff)-127+15;
  u32 man=(u.u>>13)&0x3ff;
  if(exp<=0) sh=(u16)sign;
  else if(exp>=31) sh=(u16)(sign|0x7c00);
  else sh=(u16)(sign|(exp<<10)|man);
  for(i32 b=0;b<nb;b++){ memcpy(dst,&sh,2); dst+=2; memset(dst,0x88,16); dst+=16; }
}

int exp_synth_qwen_tiny(const char *out_path){
  ModelCfg c={.dim=64,.hidden_dim=128,.n_layers=2,.n_heads=4,.n_kv_heads=2,
              .vocab=128,.seq_len=64,.head_dim=16,.eps=1e-6f,.rope_theta=1000000.f};
  u8 arch=ARCH_QWEN3, flags=F_QK_NORM|F_TIE_EMBD;
  enum { MAXS=32 }; Slot slots[MAXS]; u32 ns=0; u8 *blobs[MAXS]; u32 bsz[MAXS];
#define ADD(r,ly,ty,ne) do{ \
  slots[ns].role=(u8)(r); slots[ns].layer=(u16)(ly); slots[ns].type=(u8)(ty); \
  u32 nb=(u32)ggml_type_size((ty),(ne)); slots[ns].nbytes=nb; \
  blobs[ns]=calloc(1,nb); bsz[ns]=nb; \
  if((ty)==T_Q4_0) pack_q4_0_const(blobs[ns],(i32)(ne),0.02f); \
  else if((ty)==T_F32){ for(u32 i=0;i<(ne);i++) ((f32*)blobs[ns])[i]=1.f; } \
  ns++; \
} while(0)
  ADD(R_TOK_EMBD,0xFFFF,T_Q4_0,(u64)c.vocab*c.dim);
  ADD(R_OUT_NORM,0xFFFF,T_F32,(u64)c.dim);
  for(i32 L=0;L<c.n_layers;L++){
    ADD(R_ATTN_NORM,L,T_F32,(u64)c.dim);
    ADD(R_ATTN_Q,L,T_Q4_0,(u64)c.n_heads*c.head_dim*c.dim);
    ADD(R_ATTN_K,L,T_Q4_0,(u64)c.n_kv_heads*c.head_dim*c.dim);
    ADD(R_ATTN_V,L,T_Q4_0,(u64)c.n_kv_heads*c.head_dim*c.dim);
    ADD(R_ATTN_O,L,T_Q4_0,(u64)c.dim*c.n_heads*c.head_dim);
    ADD(R_ATTN_Q_NORM,L,T_F32,(u64)c.head_dim);
    ADD(R_ATTN_K_NORM,L,T_F32,(u64)c.head_dim);
    ADD(R_FFN_NORM,L,T_F32,(u64)c.dim);
    ADD(R_FFN_GATE,L,T_Q4_0,(u64)c.hidden_dim*c.dim);
    ADD(R_FFN_UP,L,T_Q4_0,(u64)c.hidden_dim*c.dim);
    ADD(R_FFN_DOWN,L,T_Q4_0,(u64)c.dim*c.hidden_dim);
  }
#undef ADD
  u64 cur=g2bx_layout_slots(slots,ns);
  FILE *o=fopen(out_path,"w+b"); if(!o) return -1;
  int wrc=0;
  if(g2bx_write_header(o,arch,flags,&c,slots,ns)) wrc=-1;
  else if(g2bx_write_blob(o,slots,ns,blobs,bsz,cur)) wrc=-1;
  else if(g2bx_write_footer(o)) wrc=-1;
  fclose(o);
  for(u32 i=0;i<ns;i++) free(blobs[i]);
  if(wrc){ fprintf(stderr,"synth: write error on %s\n",out_path); return -1; }
  fprintf(stderr,"synth qwen-tiny -> %s (%llu B, %u slots)\n",
    out_path,(unsigned long long)cur,ns);
  return 0;
}
