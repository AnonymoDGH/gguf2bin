/* L4 — GGUF → G2BX (formato propio denso, indexado por rol) — v4.7 */
#include "internal/g2b.h"
#include "internal/g2bx_io.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
static int parse_name(const char *name, u8 *role, u16 *layer){
  *layer=0xFFFF;
  if(!strcmp(name,"token_embd.weight")){ *role=R_TOK_EMBD; return 0; }
  if(!strcmp(name,"token_embd_norm.weight")){ *role=R_EMBD_NORM; return 0; }
  if(!strcmp(name,"output_norm.weight")){ *role=R_OUT_NORM; return 0; }
  if(!strcmp(name,"output.weight")){ *role=R_OUTPUT; return 0; }
  if(strncmp(name,"blk.",4)) return -1;
  int L=0; const char *p=name+4;
  while(*p>='0'&&*p<='9'){ L=L*10+(*p-'0'); p++; }
  if(*p!='.') return -1; p++;
  *layer=(u16)L;
  if(!strcmp(p,"attn_norm.weight")){ *role=R_ATTN_NORM; return 0; }
  if(!strcmp(p,"attn_q.weight")){ *role=R_ATTN_Q; return 0; }
  if(!strcmp(p,"attn_k.weight")){ *role=R_ATTN_K; return 0; }
  if(!strcmp(p,"attn_v.weight")){ *role=R_ATTN_V; return 0; }
  if(!strcmp(p,"attn_output.weight")){ *role=R_ATTN_O; return 0; }
  if(!strcmp(p,"attn_q_norm.weight")){ *role=R_ATTN_Q_NORM; return 0; }
  if(!strcmp(p,"attn_k_norm.weight")){ *role=R_ATTN_K_NORM; return 0; }
  if(!strcmp(p,"attn_q.bias")){ *role=R_ATTN_Q_BIAS; return 0; }
  if(!strcmp(p,"attn_k.bias")){ *role=R_ATTN_K_BIAS; return 0; }
  if(!strcmp(p,"attn_v.bias")){ *role=R_ATTN_V_BIAS; return 0; }
  if(!strcmp(p,"ffn_norm.weight")){ *role=R_FFN_NORM; return 0; }
  if(!strcmp(p,"post_attention_norm.weight")){ *role=R_FFN_NORM; return 0; } /* qwen35: norm pre-FFN */
  if(!strcmp(p,"ffn_gate.weight")){ *role=R_FFN_GATE; return 0; }
  if(!strcmp(p,"ffn_up.weight")){ *role=R_FFN_UP; return 0; }
  if(!strcmp(p,"ffn_down.weight")){ *role=R_FFN_DOWN; return 0; }
  if(!strcmp(p,"attn_qkv.weight")){ *role=R_ATTN_QKV; return 0; }
  if(!strcmp(p,"attn_gate.weight")){ *role=R_ATTN_GATE; return 0; }
  if(!strcmp(p,"ssm_a")){ *role=R_SSM_A; return 0; }
  if(!strcmp(p,"ssm_dt.bias")){ *role=R_SSM_DT; return 0; }
  if(!strcmp(p,"ssm_conv1d.weight")){ *role=R_SSM_CONV; return 0; }
  if(!strcmp(p,"ssm_alpha.weight")){ *role=R_SSM_ALPHA; return 0; }
  if(!strcmp(p,"ssm_beta.weight")){ *role=R_SSM_BETA; return 0; }
  if(!strcmp(p,"ssm_norm.weight")){ *role=R_SSM_NORM; return 0; }
  if(!strcmp(p,"ssm_out.weight")){ *role=R_SSM_OUT; return 0; }
  if(!strcmp(p,"shortconv.conv.weight")){ *role=R_CONV_W; return 0; }
  if(!strcmp(p,"shortconv.in_proj.weight")){ *role=R_CONV_IN; return 0; }
  if(!strcmp(p,"shortconv.out_proj.weight")){ *role=R_CONV_OUT; return 0; }
  return -1;
}
static i64 meta_pref(GGUF *g, const char *arch, const char *suf){
  char k[96];
  const char *prefs[4]; int np=0;
  if(arch && arch[0]) prefs[np++]=arch;
  if(!arch || (strcmp(arch,"llama")&&strcmp(arch,"qwen2")&&strcmp(arch,"qwen2moe")&&strcmp(arch,"qwen3"))) { prefs[np++]="qwen3"; prefs[np++]="qwen2"; }
  prefs[np++]="llama";
  for(int i=0;i<np;i++){ snprintf(k,sizeof k,"%s.%s",prefs[i],suf); i64 v=gguf_meta_i64(g,k); if(v) return v; }
  return 0;
}
static f32 meta_preff(GGUF *g, const char *arch, const char *suf){
  char k[96];
  const char *prefs[4]; int np=0;
  if(arch && arch[0]) prefs[np++]=arch;
  if(!arch || (strcmp(arch,"llama")&&strcmp(arch,"qwen2")&&strcmp(arch,"qwen2moe")&&strcmp(arch,"qwen3"))) { prefs[np++]="qwen3"; prefs[np++]="qwen2"; }
  prefs[np++]="llama";
  for(int i=0;i<np;i++){ snprintf(k,sizeof k,"%s.%s",prefs[i],suf); f32 v=gguf_meta_f32(g,k); if(v!=0.f) return v; }
  return 0;
}
static int read_cfg(GGUF *g, ModelCfg *c, u8 *arch, u8 *flags){
  memset(c,0,sizeof *c); *flags=0;
  char aname[64]={0}; gguf_meta_str(g,"general.architecture",aname,sizeof aname);
  /* qwen35: híbrido gated delta-net + atención completa cada N capas */
  const int is_qwen35=!strcmp(aname,"qwen35");
  /* Stub bailingmoe3 / MLA+MoE+SSM: no soportado en runtime denso Qwen/Llama */
  if(aname[0] && (!strcmp(aname,"bailingmoe3") || !strcmp(aname,"bailingmoe") || strstr(aname,"moe3"))){
    fprintf(stderr,"g2bx: architecture '%s' unsupported (MoE %lld experts + MLA + SSM). Dense Qwen3/Qwen2/Llama only.\n",
      aname, (long long)gguf_meta_i64(g,"bailingmoe3.expert_count"));
    fprintf(stderr,"g2bx: Ling-3.0-tiny uses MLA (q_lora/kv_lora) + 128 experts + IQ1_S; requires llama.cpp.\n");
    return -1;
  }
  /* Arquitecturas conocidas LLM/Qwen; cualquier otra (p.ej. dflash) se deduce por heurística */
  const int is_llama=!strcmp(aname,"llama");
  const int is_qwen =!strcmp(aname,"qwen2")||!strcmp(aname,"qwen2moe")||!strcmp(aname,"qwen3")||is_qwen35;
  const int is_lfm2 =!strncmp(aname,"lfm2",4);
  if(is_llama) *arch=ARCH_LLAMA;
  else if(is_lfm2) *arch=ARCH_LFM2;
  else if(is_qwen35) *arch=ARCH_QWEN35;
  else {
    *arch = is_qwen ? ARCH_QWEN2 : ARCH_QWEN3; /* custom -> NEOX/Qwen por defecto */
    if(!is_qwen && aname[0]){
      int looks_qwen = gguf_by_name(g,"blk.0.attn_q_norm.weight")!=NULL
                    || gguf_by_name(g,"blk.0.attn_k_norm.weight")!=NULL
                    || meta_pref(g,aname,"attention.key_length")>0;
      if(!looks_qwen) *arch=ARCH_LLAMA;
    }
  }
  const char *p = aname[0]? aname : (*arch==ARCH_LLAMA?"llama":*arch==ARCH_QWEN2?"qwen2":"qwen3");
  c->dim        =(i32)meta_pref(g,p,"embedding_length");
  c->hidden_dim =(i32)meta_pref(g,p,"feed_forward_length");
  c->n_layers   =(i32)meta_pref(g,p,"block_count");
  c->n_heads    =(i32)meta_pref(g,p,"attention.head_count");
  c->n_kv_heads =(i32)meta_pref(g,p,"attention.head_count_kv");
  c->vocab      =(i32)gguf_meta_arr_len(g,"tokenizer.ggml.tokens");
  if(!c->vocab) c->vocab=(i32)meta_pref(g,p,"vocab_size");
  c->seq_len    =(i32)meta_pref(g,p,"context_length");
  c->eps        =meta_preff(g,p,"attention.layer_norm_rms_epsilon");
  if(c->eps==0.f) c->eps=1e-6f;
  c->head_dim   =(i32)meta_pref(g,p,"attention.key_length");
  if(!c->head_dim && c->n_heads) c->head_dim=c->dim/c->n_heads;
  /* LFM2: head_count_kv es array por capa (0=conv); inferir de attn_k dims */
  if(!c->n_kv_heads || *arch==ARCH_LFM2){
    for(u64 i=0;i<g->n_tensors;i++){
      const char *nm=g->t[i].name;
      size_t l=strlen(nm);
      if(l>=13 && !strcmp(nm+l-13,"attn_k.weight") && g->t[i].n_dims==2 && c->head_dim){
        u64 kvdim=g->t[i].dims[1]>g->t[i].dims[0]?g->t[i].dims[0]:g->t[i].dims[1];
        if(kvdim && kvdim% (u64)c->head_dim==0){ c->n_kv_heads=(i32)(kvdim/(u64)c->head_dim); break; }
      }
    }
  }
  c->rope_theta =meta_preff(g,p,"rope.freq_base");
  if(c->rope_theta==0.f) c->rope_theta=(*arch==ARCH_LLAMA)?10000.f:1000000.f;
  if(!c->n_kv_heads) c->n_kv_heads=c->n_heads;
  /* qwen35: params del gated delta net */
  if(*arch==ARCH_QWEN35){
    c->fa_interval =(i32)meta_pref(g,p,"full_attention_interval"); if(c->fa_interval<=0) c->fa_interval=4;
    c->ssm_d_state =(i32)meta_pref(g,p,"ssm.state_size");
    c->ssm_n_group =(i32)meta_pref(g,p,"ssm.group_count");
    c->ssm_dt_rank =(i32)meta_pref(g,p,"ssm.time_step_rank");
    c->ssm_inner   =(i32)meta_pref(g,p,"ssm.inner_size");
    c->ssm_d_conv  =(i32)meta_pref(g,p,"ssm.conv_kernel"); if(c->ssm_d_conv<=0) c->ssm_d_conv=4;
    c->n_rot       =(i32)meta_pref(g,p,"rope.dimension_count");
    if(!c->n_rot) c->n_rot=c->head_dim;
    if(c->ssm_d_state<=0||c->ssm_dt_rank<=0||c->ssm_n_group<=0||c->ssm_inner<=0){
      fprintf(stderr,"g2bx: qwen35 missing full ssm params\n"); return -1;
    }
  } else { c->n_rot=c->head_dim; }
  if(!c->vocab){
    GTensor *e=gguf_by_name(g,"token_embd.weight");
    if(e && e->n_dims>=2){ u64 a=e->dims[0], b=e->dims[1]; c->vocab=(i32)(a>b?a:b); if(!c->dim) c->dim=(i32)(a<b?a:b); }
  }
  if(!gguf_by_name(g,"output.weight")) *flags|=F_TIE_EMBD;
  if(gguf_by_name(g,"blk.0.attn_q_norm.weight") || gguf_by_name(g,"blk.0.attn_k_norm.weight")) *flags|=F_QK_NORM;
  else if(*arch!=ARCH_LLAMA) *flags|=F_QK_NORM;
  if(c->dim<=0||c->n_layers<=0||c->n_heads<=0){ fprintf(stderr,"g2bx: incomplete cfg arch=%s dim=%d layers=%d\n",aname,c->dim,c->n_layers); return -1; }
  if(c->seq_len<=0) c->seq_len=2048;
  if(c->seq_len>32768) c->seq_len=32768; /* cap razonable; --ctx lo baja en runtime */
  return 0;
}
static u64 ne_of(const GTensor *t){ u64 n=1; for(u32 i=0;i<t->n_dims;i++) n*=t->dims[i]; return n; }
static int is_weight_role(u8 role){
  switch(role){ case R_TOK_EMBD: case R_OUTPUT: case R_ATTN_Q: case R_ATTN_K: case R_ATTN_V: case R_ATTN_O:
    case R_FFN_GATE: case R_FFN_UP: case R_FFN_DOWN:
    case R_CONV_IN: case R_CONV_OUT:
    case R_ATTN_QKV: case R_ATTN_GATE: case R_SSM_OUT: return 1; default: return 0; }
}
/* Longitud de fila (ne0) de un peso por rol: los kernels de bloque exigen
 * fila % bloque == 0, no basta con que el TOTAL lo sea (dim=896/576 con
 * bloques de 256 cortaba superbloques entre filas). */
static u64 weight_row_len(u8 role, const ModelCfg *c){
  switch(role){
    case R_FFN_DOWN: return (u64)c->hidden_dim;
    case R_ATTN_O: return (u64)c->n_heads*(u64)c->head_dim;
    case R_SSM_OUT: return (u64)c->ssm_inner;
    default: return (u64)c->dim;
  }
}
/* Q4_0 con búsqueda de escala (v5.2). Antes: d = amax/7 y redondeo, que deja
 * sin usar el nivel -8 y fija la escala por el valor extremo del bloque. Ahora
 * se prueban varias escalas alrededor de max/-8 (el elemento de mayor |x| cae
 * en -8, rango completo [-8,7]) y, para los niveles de cada una, la escala de
 * mínimos cuadrados d = Σx·l/Σl²; gana la de menor error cuadrático. Mismo
 * formato y mismos kernels: solo cambia qué bytes se escriben. */
void q4_0_quant_block(const f32 *x, u8 *dst){
  f32 amax=0, vmax=0;
  for(int i=0;i<32;i++){ f32 a=fabsf(x[i]); if(a>amax){ amax=a; vmax=x[i]; } }
  if(!(amax>0.f) || !(amax<3e38f)){ u16 z=f32_to_half(1e-9f); memcpy(dst,&z,2); memset(dst+2,0x88,16); return; }
  i8 best_l[32]; f32 best_d=amax/7.f; double best_err=1e300;
  for(int is=-12; is<=6; is++){
    const f32 iscale=-(8.f+0.25f*(f32)is)/vmax;
    i8 l[32]; double sxl=0, sl2=0, sx2=0;
    for(int i=0;i<32;i++){
      int q=(int)lroundf(iscale*x[i]); if(q<-8) q=-8; else if(q>7) q=7;
      l[i]=(i8)q; sxl+=(double)x[i]*q; sl2+=(double)q*q; sx2+=(double)x[i]*x[i];
    }
    if(!(sl2>0)) continue;
    /* la escala se guarda en fp16: evaluar el error con la que de verdad se usará */
    f32 d=half_to_float(f32_to_half((f32)(sxl/sl2)));
    if(!(d!=0.f)) continue;
    double err=sx2-2.0*d*sxl+(double)d*d*sl2;
    if(err<best_err){ best_err=err; best_d=d; memcpy(best_l,l,32); }
  }
  if(best_err>=1e300){ /* sin candidato válido: esquema antiguo */
    for(int i=0;i<32;i++){ int q=(int)lroundf(x[i]/best_d); if(q<-8)q=-8; else if(q>7)q=7; best_l[i]=(i8)q; }
  }
  u16 sd=f32_to_half(best_d); memcpy(dst,&sd,2);
  for(int j=0;j<16;j++) dst[2+j]=(u8)((best_l[j]+8)|((best_l[j+16]+8)<<4));
}
/* Q4_0 ponderado por importancia (imatrix): minimiza Σ wᵢ(xᵢ - d·qᵢ)² con
 * wᵢ = impᵢ·sqrt(σ² + xᵢ²) (σ² = media de x² del bloque). Busca la escala como
 * q4_0_quant_block y luego la refina alternando redondeo / mínimos cuadrados. */
void q4_0_quant_block_w(const f32 *x, const f32 *imp, u8 *dst){
  if(!imp){ q4_0_quant_block(x,dst); return; }
  f32 amax=0, vmax=0; double s2=0;
  for(int i=0;i<32;i++){ f32 a=fabsf(x[i]); s2+=(double)x[i]*x[i]; if(a>amax){ amax=a; vmax=x[i]; } }
  if(!(amax>0.f) || !(amax<3e38f)){ u16 z=f32_to_half(1e-9f); memcpy(dst,&z,2); memset(dst+2,0x88,16); return; }
  const double sig2=s2/32.0;
  double w[32]; double wsum=0;
  for(int i=0;i<32;i++){ double ii=imp[i]>0.f?(double)imp[i]:0.0; w[i]=ii*sqrt(sig2+(double)x[i]*x[i]); wsum+=w[i]; }
  if(!(wsum>0)){ q4_0_quant_block(x,dst); return; }
  i8 best_l[32]; f32 best_d=amax/7.f; double best_err=1e300;
  for(int is=-16; is<=8; is++){
    const f32 iscale=-(8.f+0.25f*(f32)is)/vmax;
    i8 l[32]; double sxl=0, sl2=0, sx2=0;
    for(int i=0;i<32;i++){
      int q=(int)lroundf(iscale*x[i]); if(q<-8) q=-8; else if(q>7) q=7;
      l[i]=(i8)q; sxl+=w[i]*x[i]*q; sl2+=w[i]*q*q; sx2+=w[i]*x[i]*x[i];
    }
    if(!(sl2>0)) continue;
    f32 d=half_to_float(f32_to_half((f32)(sxl/sl2)));
    if(!(d!=0.f)) continue;
    double err=sx2-2.0*d*sxl+(double)d*d*sl2;
    if(err<best_err){ best_err=err; best_d=d; memcpy(best_l,l,32); }
  }
  if(best_err>=1e300){ q4_0_quant_block(x,dst); return; }
  for(int it=0; it<4; it++){ /* refinado: redondear con d, recalcular d */
    i8 l[32]; double sxl=0, sl2=0, sx2=0; const f32 inv=1.f/best_d;
    for(int i=0;i<32;i++){
      int q=(int)lroundf(x[i]*inv); if(q<-8) q=-8; else if(q>7) q=7;
      l[i]=(i8)q; sxl+=w[i]*x[i]*q; sl2+=w[i]*q*q; sx2+=w[i]*x[i]*x[i];
    }
    if(!(sl2>0)) break;
    f32 d=half_to_float(f32_to_half((f32)(sxl/sl2)));
    if(!(d!=0.f)) break;
    double err=sx2-2.0*d*sxl+(double)d*d*sl2;
    if(!(err<best_err*(1.0-1e-9))) break;
    best_err=err; best_d=d; memcpy(best_l,l,32);
  }
  u16 sd=f32_to_half(best_d); memcpy(dst,&sd,2);
  for(int j=0;j<16;j++) dst[2+j]=(u8)((best_l[j]+8)|((best_l[j+16]+8)<<4));
}
/* Q4_0S: escala fp16 UNICA por superbloque de 256 elems (130B vs 144B) */
static u8 *convert_tensor_q4_0s(const u8 *src, u32 srctype, u64 ne){
  if(ne%256) return NULL;
  u64 nsb=ne/256;
  u8 *out=malloc((size_t)(nsb*130));
  if(!out) return NULL;
  f32 blk[256];
  for(u64 sb=0;sb<nsb;sb++){
    u64 bs=ggml_block_size(srctype);
    f32 amax=0;
    for(u64 j=0;j<256;j+=bs){
      gguf_dequant(srctype,(u8*)(src+ (size_t)((sb*256+j)/bs)*ggml_type_bytes(srctype)),blk+j,bs);
    }
    for(int i=0;i<256;i++){ f32 a=fabsf(blk[i]); if(a>amax) amax=a; }
    f32 d=amax/7.0f; if(d<=0) d=1e-9f;
    u16 sd=f32_to_half(d); memcpy(out+sb*130,&sd,2);
    for(int g=0;g<8;g++){
      u8 *dst=out+sb*130+2+g*16;
      const f32 *xg=blk+g*32;
      for(int j=0;j<16;j++){
        int q0=(int)lroundf(xg[j]/d)+8; int q1=(int)lroundf(xg[j+16]/d)+8;
        if(q0<0)q0=0; else if(q0>15)q0=15; if(q1<0)q1=0; else if(q1>15)q1=15;
        dst[j]=(u8)(q0|(q1<<4));
      }
    }
  }
  return out;
}
/* Q4_0S_PSY: 2 escalas por 256 (baja 128 + alta 128) — psicoacústico 132B */
static u8 *convert_tensor_q4_0s_psy(const u8 *src, u32 srctype, u64 ne){
  if(ne%256) return NULL;
  u64 nsb=ne/256;
  u8 *out=malloc((size_t)(nsb*132));
  if(!out) return NULL;
  f32 blk[256];
  for(u64 sb=0;sb<nsb;sb++){
    u64 bs=ggml_block_size(srctype);
    for(u64 j=0;j<256;j+=bs){
      gguf_dequant(srctype,(u8*)(src+ (size_t)((sb*256+j)/bs)*ggml_type_bytes(srctype)),blk+j,bs);
    }
    f32 amax0=0, amax1=0;
    for(int i=0;i<128;i++){ f32 a=fabsf(blk[i]); if(a>amax0) amax0=a; }
    for(int i=128;i<256;i++){ f32 a=fabsf(blk[i]); if(a>amax1) amax1=a; }
    f32 d0=amax0/7.0f; if(d0<=0) d0=1e-9f;
    f32 d1=amax1/7.0f; if(d1<=0) d1=1e-9f;
    u16 s0=f32_to_half(d0), s1=f32_to_half(d1);
    memcpy(out+sb*132,&s0,2); memcpy(out+sb*132+2,&s1,2);
    for(int g=0;g<8;g++){
      f32 d = g<4 ? d0 : d1;
      u8 *dst=out+sb*132+4+g*16;
      const f32 *xg=blk+g*32;
      for(int j=0;j<16;j++){
        int q0=(int)lroundf(xg[j]/d)+8; int q1=(int)lroundf(xg[j+16]/d)+8;
        if(q0<0)q0=0; else if(q0>15)q0=15; if(q1<0)q1=0; else if(q1>15)q1=15;
        dst[j]=(u8)(q0|(q1<<4));
      }
    }
  }
  return out;
}
static u8 *convert_tensor_q4_0_imp(const u8 *src, u32 srctype, u64 ne, const f32 *imp, u64 rl){
  if(ne%32) return NULL;
  if(imp && (!rl || rl%32 || ne%rl)) imp=NULL;
  u64 nb=ne/32; u8 *out=malloc(nb*18); if(!out) return NULL;
  u64 bs = ggml_block_size(srctype); /* 1=F32/F16, 32=Q4/Q8, 256=K-quants */
  if(bs<=1){
    u64 st = ggml_type_bytes(srctype)*32;
    #pragma omp parallel for schedule(static)
    for(i64 b=0;b<(i64)nb;b++){ f32 blk[32]; gguf_dequant(srctype,(u8*)(src+(u64)b*st),blk,32);
      if(imp) q4_0_quant_block_w(blk,imp+((u64)b*32)%rl,out+(u64)b*18); else q4_0_quant_block(blk,out+(u64)b*18); }
    return out;
  }
  if(imp && rl%bs) imp=NULL;
  /* bloques de bs elementos (32 o 256): dequant el bloque entero y re-cuantizar en trozos de 32 */
  u64 src_bytes = ggml_type_bytes(srctype);
  #pragma omp parallel for schedule(static)
  for(i64 sb=0; sb<(i64)(ne/bs); sb++){
    f32 blk[256];
    gguf_dequant(srctype,(u8*)(src+(u64)sb*src_bytes),blk,bs);
    for(u64 j=0;j<bs;j+=32){
      if(imp) q4_0_quant_block_w(blk+j,imp+((u64)sb*bs+j)%rl,out+((u64)sb*bs+j)/32*18);
      else q4_0_quant_block(blk+j,out+((u64)sb*bs+j)/32*18);
    }
  }
  return out;
}
static int g_force_q4s=0, g_force_q4s_psy=0, g_force_q4vvc=0;
void g2bx_set_q4s(int v){ g_force_q4s=v; }
void g2bx_set_q4s_psy(int v){ g_force_q4s_psy=v; }
void g2bx_set_q4vvc(int v){ g_force_q4vvc=v; }
static u8 *convert_tensor_q4_vvc(const u8 *src, u32 srctype, u64 ne){
  if(ne%256) return NULL;
  u64 nsb=ne/256;
  u8 *out=malloc((size_t)(nsb*98));
  if(!out) return NULL;
  f32 blk[256];
  for(u64 sb=0; sb<nsb; sb++){
    u64 bs=ggml_block_size(srctype);
    for(u64 j=0;j<256;j+=bs) gguf_dequant(srctype,(u8*)(src+(size_t)((sb*256+j)/bs)*ggml_type_bytes(srctype)),blk+j,bs);
    f32 amax=0; for(int i=0;i<256;i++){ f32 a=fabsf(blk[i]); if(a>amax) amax=a; }
    f32 d=amax/4.0f; if(d<=0) d=1e-9f;
    u16 sd=f32_to_half(d); memcpy(out+sb*98,&sd,2);
    u8 q4[256];
    for(int i=0;i<256;i++){
      int q=(int)lroundf(blk[i]/d)+8; if(q<0)q=0; else if(q>15)q=15;
      q4[i]=(u8)q;
    }
    memset(out+sb*98+2,0,96);
    for(int i=0;i<256;i++){
      int v=q4[i]-5; if(v<0)v=0; else if(v>7)v=7;
      int bpos=i*3, byte=bpos>>3, bit=bpos&7;
      out[sb*98+2+byte]|= (u8)((v&7)<<bit);
      if(bit>5) out[sb*98+2+byte+1]|= (u8)((v>> (8-bit))&7);
    }
  }
  return out;
}
int g2bx_pack(const char *gguf_path, const char *out_path){
  return g2bx_pack_prune(gguf_path, out_path, 0, 0.f);
}
int g2bx_pack_ex(const char *gguf_path, const char *out_path, int downq4){
  return g2bx_pack_prune(gguf_path, out_path, downq4, 0.f);
}

/* ── Poda estructurada FFN (efecto MoE sin reentrenar) ──
   Con calib_scores [n_layers x hidden] (de model_collect_stats) usa importancia
   real por activación; si es NULL, proxy Σ|gate·up| por pesos.
   Se eliminan grupos de G neuronas alineados a bloques de cuantización. */
int g2bx_pack_prune(const char *gguf_path, const char *out_path, int downq4, float prune){
  return g2bx_pack_prune_scores(gguf_path,out_path,downq4,prune,NULL);
}
int g2bx_pack_prune_scores(const char *gguf_path, const char *out_path,
                           int downq4, float prune, const f32 *calib){
  PackExtras ex; memset(&ex,0,sizeof ex); ex.ffn_calib=calib;
  return g2bx_pack_full(gguf_path,out_path,downq4,prune,&ex);
}
/* Fila del head desde el tensor GGUF original (máxima precisión disponible). */
typedef struct { const u8 *p; u32 type; i32 dim; u64 stride; } HeadSrc;
static int head_src_row(void *ud, i32 row, f32 *out){
  const HeadSrc *h=ud;
  gguf_dequant(h->type,(u8*)(h->p+(size_t)row*h->stride),out,(u64)h->dim);
  return 0;
}
int g2bx_pack_full(const char *gguf_path, const char *out_path,
                   int downq4, float prune, const PackExtras *ex){
  const f32 *calib=ex?ex->ffn_calib:NULL;
  GGUF g; if(gguf_load(gguf_path,&g)) return -1;
  ModelCfg c; u8 arch, flags; if(read_cfg(&g,&c,&arch,&flags)){ gguf_free(&g); return -1; }
  if(!(prune>0.001f) || prune>=0.9f || c.hidden_dim<=0){ prune=0.f; }
  const u64 cap=g.n_tensors+3; /* +3: slots R_HEAD_* de la criba */
  Slot *slots=calloc(cap,sizeof(Slot)); u32 ns=0;
  u64 *ne_arr=calloc(cap,sizeof(u64)); u8 **src_ptr=calloc(cap,sizeof(u8*)); u32 *src_sz=calloc(cap,sizeof(u32)); u8 **conv_ptr=calloc(cap,sizeof(u8*));
  if(!slots||!ne_arr||!src_ptr||!src_sz||!conv_ptr){
    fprintf(stderr,"g2bx: OOM\n"); free(slots); free(ne_arr); free(src_ptr); free(src_sz); free(conv_ptr); gguf_free(&g); return -1;
  }
  u32 skipped_unknown=0, skipped_type=0;
  for(u64 i=0;i<g.n_tensors;i++){
    u8 role; u16 layer; if(parse_name(g.t[i].name,&role,&layer)){ skipped_unknown++; continue; }
    u32 ty=g.t[i].type;
    if(ty!=T_F32 && ty!=T_F16 && ty!=T_Q4_0 && ty!=T_Q4_1 && ty!=T_Q5_0 && ty!=T_Q8_0
     && ty!=T_Q2_K && ty!=T_Q3_K && ty!=T_Q4_K && ty!=T_Q5_K && ty!=T_Q6_K && ty!=T_Q8_K
     && ty!=T_IQ2_XXS && ty!=T_IQ2_XS && ty!=T_IQ2_S && ty!=T_IQ3_XXS && ty!=T_IQ3_S
     && ty!=T_IQ1_S && ty!=T_IQ1_M && ty!=T_IQ4_NL && ty!=T_IQ4_XS){
      fprintf(stderr,"g2bx: type %u unsupported in tensor %s (skipped)\n", ty, g.t[i].name);
      skipped_type++; continue;
    }
    u64 ne=ne_of(&g.t[i]); u64 nbytes64=ggml_type_size(g.t[i].type,ne);
    if(nbytes64>UINT32_MAX){ /* Slot.nbytes es u32 (SPEC §3): truncar corrompería el archivo */
      fprintf(stderr,"g2bx: tensor %s is %llu bytes (>4 GB, unsupported by G2BX slots)\n",
        g.t[i].name,(unsigned long long)nbytes64);
      free(slots); free(src_ptr); free(src_sz); free(ne_arr); free(conv_ptr); gguf_free(&g); return -1;
    }
    u32 nbytes=(u32)nbytes64;
    u8 *tp=gguf_tensor_ptr(&g,&g.t[i]);
    if(!tp){ fprintf(stderr,"g2bx: tensor %s outside file (skipped)\n", g.t[i].name); skipped_type++; continue; }
    slots[ns].role=role; slots[ns].layer=layer; slots[ns].type=(u8)g.t[i].type; slots[ns].nbytes=nbytes;
    src_ptr[ns]=tp; src_sz[ns]=nbytes; ne_arr[ns]=ne; ns++;
  }
  if(skipped_type)
    fprintf(stderr,"g2bx: %u tensors skipped (unsupported type)\n", skipped_type);
  if(!ns){ fprintf(stderr,"g2bx: 0 tensors recognized\n"); free(slots); free(src_ptr); free(src_sz); free(ne_arr); free(conv_ptr); gguf_free(&g); return -1; }
  { int has_embd=0; for(u32 i=0;i<ns;i++) if(slots[i].role==R_TOK_EMBD){ has_embd=1; break; }
    if(!has_embd)
      fprintf(stderr,"g2bx: WARNING - no token_embd.weight: draft/decode-only model\n");
  }
  for(u32 a=0;a<ns;a++) for(u32 b=a+1;b<ns;b++){
    int la=slots[a].layer==0xFFFF?-1:(int)slots[a].layer; int lb=slots[b].layer==0xFFFF?-1:(int)slots[b].layer;
    if(lb<la || (lb==la && slots[b].role<slots[a].role)){
      Slot ts=slots[a]; slots[a]=slots[b]; slots[b]=ts; u8 *tp=src_ptr[a]; src_ptr[a]=src_ptr[b]; src_ptr[b]=tp; u32 tz=src_sz[a]; src_sz[a]=src_sz[b]; src_sz[b]=tz; u64 tn=ne_arr[a]; ne_arr[a]=ne_arr[b]; ne_arr[b]=tn;
    }
  }

  /* head original (antes de convertir a Q4_0): fuente de la criba */
  HeadSrc hsrc; memset(&hsrc,0,sizeof hsrc); i32 head_i=-1;
  for(u32 i=0;i<ns;i++){
    if(slots[i].layer!=0xFFFF) continue;
    if(slots[i].role==R_OUTPUT){ head_i=(i32)i; break; }
    if(slots[i].role==R_TOK_EMBD) head_i=(i32)i;
  }
  if(head_i>=0){ hsrc.p=src_ptr[head_i]; hsrc.type=slots[head_i].type; hsrc.dim=c.dim;
                 hsrc.stride=row_stride(hsrc.type,c.dim); }

  /* ── poda FFN por capas ── */
  if(prune>0.f){
    const i32 dim=c.dim, hidden=c.hidden_dim;
    u32 G=32;
    for(i32 L=0;L<c.n_layers && G==32;L++){
      /* granularidad = mayor block_size entre los tres tensores */
      for(u32 i=0;i<ns;i++){
        if(slots[i].layer==(u16)L &&
           (slots[i].role==R_FFN_GATE||slots[i].role==R_FFN_UP||slots[i].role==R_FFN_DOWN)){
          u64 bs=ggml_block_size(slots[i].type);
          if(bs>G) G=(u32)bs;
        }
      }
    }
    if(hidden%G || dim%G){
      fprintf(stderr,"prune: hidden=%d not aligned to %u - prune disabled\n",hidden,G);
      prune=0.f;
    } else {
      u32 nblk_total=hidden/G;
      u32 keep=nblk_total-(u32)(nblk_total*prune+0.5f);
      if(keep<2) keep=2;
      u8 *kept=malloc((size_t)hidden);
      f32 *grow=malloc((size_t)dim*sizeof(f32)), *urw=malloc((size_t)dim*sizeof(f32));
      u64 *bscore=malloc((size_t)nblk_total*sizeof(u64));
      u32 *order=malloc((size_t)nblk_total*sizeof(u32));
      if(!kept||!grow||!urw||!bscore||!order){
        fprintf(stderr,"prune: OOM - disabled\n"); prune=0.f;
      } else {
        i32 new_hidden=(i32)(keep*(u32)G);
        if(arch==ARCH_LFM2 && new_hidden<3*dim){
          fprintf(stderr,"prune: LFM2 needs hidden>=3*dim (%d); prune disabled\n",3*dim);
          prune=0.f; free(kept); free(grow); free(urw); free(bscore); free(order); goto skip_prune;
        }
        u64 old_bytes=0,new_bytes=0; int prune_oom=0;
        for(i32 L=0;L<c.n_layers;L++){
          Slot *sg=NULL,*su=NULL,*sd=NULL;
          for(u32 i=0;i<ns;i++){
            if(slots[i].layer!=(u16)L) continue;
            if(slots[i].role==R_FFN_GATE) sg=&slots[i];
            else if(slots[i].role==R_FFN_UP) su=&slots[i];
            else if(slots[i].role==R_FFN_DOWN) sd=&slots[i];
          }
          if(!sg||!su||!sd) continue;
          i32 ig=-1,iu=-1,id_=-1;
          for(u32 i=0;i<ns;i++){
            if(&slots[i]==sg) ig=(i32)i;
            else if(&slots[i]==su) iu=(i32)i;
            else if(&slots[i]==sd) id_=(i32)i;
          }
          const u8 *gp=src_ptr[ig], *up=src_ptr[iu], *dp=src_ptr[id_];
          u32 tg=sg->type, tu=su->type, td=sd->type;
          size_t grs=ggml_type_size(tg,(u64)dim), urs=ggml_type_size(tu,(u64)dim);
          size_t drs_old=ggml_type_size(td,(u64)hidden);
          /* bytes de un grupo de G neuronas en una fila de down: G es múltiplo del
           * bloque de td (G = mayor block_size), pero td puede tener bloque menor
           * (F16/F32 = 1, Q8_0 = 32 con G = 256): no asumir 1 bloque por grupo. */
          size_t dgb=ggml_type_size(td,(u64)G);
          /* scoring: activaciones calibradas (preferente) o proxy de pesos */
          if(calib){
            for(u32 k=0;k<nblk_total;k++){
              u64 acc=0;
              for(u32 j=0;j<G;j++){
                f32 v=calib[(size_t)L*(size_t)hidden + (size_t)k*G+j];
                acc+=(u64)(v*65536.f);
              }
              bscore[k]=acc;
            }
          } else {
            memset(bscore,0,(size_t)nblk_total*sizeof(u64));
            for(i32 hrow=0;hrow<hidden;hrow++){
              gguf_dequant(tg,gp+(size_t)hrow*grs,grow,(u64)dim);
              gguf_dequant(tu,up+(size_t)hrow*urs,urw,(u64)dim);
              u64 acc=bscore[hrow/G];
              for(i32 j=0;j<dim;j++) acc+=(u64)(fabsf(grow[j]*urw[j])*4096.f);
              bscore[hrow/G]=acc;
            }
          }
          for(u32 k=0;k<nblk_total;k++) order[k]=k;
          /* selección top-keep por score (inserción parcial simple: qsort) */
          for(u32 a=0;a+1<nblk_total;a++){ /* insertion sort descendente por score */
            u32 best=a;
            for(u32 b2=a+1;b2<nblk_total;b2++) if(bscore[order[b2]]>bscore[order[best]]) best=b2;
            if(best!=a){ u32 t=order[a]; order[a]=order[best]; order[best]=t; }
            if(a>=keep) break; /* solo se necesitan los keep primeros */
          }
          memset(kept,0,(size_t)hidden);
          for(u32 k=0;k<keep;k++){ u32 blk=order[k]; for(u32 j=0;j<G;j++) kept[blk*G+j]=1; }
          /* rebuild gate/up: copia de runs de filas */
          u8 *ng=malloc((size_t)new_hidden*grs), *nu=malloc((size_t)new_hidden*urs);
          u8 *nd=malloc((size_t)dim*(size_t)keep*dgb);
          if(!ng||!nu||!nd){ fprintf(stderr,"prune: OOM in layer %d\n",L); free(ng);free(nu);free(nd); prune_oom=1; break; }
          /* gate/up: las filas kept se copian por runs contiguos */
          { u32 i=0; u32 dst=0;
            while(i<(u32)hidden){
              while(i<(u32)hidden && !kept[i]) i++;
              if(i>=(u32)hidden) break;
              u32 r=i; while(r<(u32)hidden && kept[r]) r++;
              memcpy(ng+(size_t)dst*grs, gp+(size_t)i*grs, (size_t)(r-i)*grs);
              memcpy(nu+(size_t)dst*urs, up+(size_t)i*urs, (size_t)(r-i)*urs);
              dst+=r-i; i=r;
            }
          }
          /* down [dim,hidden]: por fila, copiar los bloques kept del eje interno */
          { u32 nb_in=(u32)hidden/G;
            for(i32 r=0;r<dim;r++){
              const u8 *srow=dp+(size_t)r*drs_old;
              u8 *drow=nd+(size_t)r*((size_t)keep*dgb);
              u32 dst=0;
              for(u32 k=0;k<nb_in;k++) if(kept[(size_t)k*G]) { memcpy(drow+(size_t)dst*dgb, srow+(size_t)k*dgb, dgb); dst++; }
            }
          }
          conv_ptr[ig]=ng; src_ptr[ig]=ng; src_sz[ig]=(u32)((size_t)new_hidden*grs);
          ne_arr[ig]=(u64)new_hidden*(u64)dim;
          sg->nbytes=src_sz[ig];
          conv_ptr[iu]=nu; src_ptr[iu]=nu; src_sz[iu]=(u32)((size_t)new_hidden*urs);
          ne_arr[iu]=(u64)new_hidden*(u64)dim;
          su->nbytes=src_sz[iu];
          conv_ptr[id_]=nd; src_ptr[id_]=nd; src_sz[id_]=(u32)((size_t)dim*(size_t)keep*dgb);
          ne_arr[id_]=(u64)dim*(u64)new_hidden;
          sd->nbytes=src_sz[id_];
          old_bytes+=grs*(size_t)hidden+urs*(size_t)hidden+drs_old*(size_t)dim;
          new_bytes+=grs*(size_t)new_hidden+urs*(size_t)new_hidden+(size_t)dim*(size_t)keep*dgb;
        }
        if(prune_oom){ /* capas a medias + hidden_dim global = archivo incoherente: abortar */
          free(kept); free(grow); free(urw); free(bscore); free(order);
          for(u32 i=0;i<ns;i++) free(conv_ptr[i]);
          free(slots); free(src_ptr); free(src_sz); free(ne_arr); free(conv_ptr); gguf_free(&g); return -1;
        }
        c.hidden_dim=new_hidden;
        fprintf(stderr,"prune: FFN %d -> %d (-%.0f%%): weights %.0f MB -> %.0f MB\n",
          hidden,new_hidden,100.f*prune,old_bytes/1048576.f,new_bytes/1048576.f);
        free(kept); free(grow); free(urw); free(bscore); free(order);
      }
    }
  }
skip_prune:

  /* F32/F16->Q4_0; --q4 convierte todos los pesos al kernel SIMD. */
  for(u32 i=0;i<ns;i++){
    int conv = 0;
    u64 rl=weight_row_len(slots[i].role,&c);
    int rows256 = rl && rl%256==0 && ne_arr[i]%256==0;
    if(is_weight_role(slots[i].role)){
      if(slots[i].type==T_F32 || slots[i].type==T_F16) conv = 1;
      else if(downq4 && slots[i].type!=T_Q4_0) conv = 1;
    }
    if(g_force_q4vvc && is_weight_role(slots[i].role) && slots[i].type!=T_Q4_VVC && rows256){
      u8 *qv=convert_tensor_q4_vvc(src_ptr[i], slots[i].type, ne_arr[i]);
      if(qv){ if(conv_ptr[i]) free(conv_ptr[i]); conv_ptr[i]=qv; src_ptr[i]=qv; slots[i].type=T_Q4_VVC; slots[i].nbytes=(u32)(ne_arr[i]/256*98); src_sz[i]=slots[i].nbytes; }
    } else if(g_force_q4s_psy && is_weight_role(slots[i].role) && slots[i].type!=T_Q4_0S_PSY && rows256){
      u8 *qs=convert_tensor_q4_0s_psy(src_ptr[i], slots[i].type, ne_arr[i]);
      if(qs){ if(conv_ptr[i]) free(conv_ptr[i]); conv_ptr[i]=qs; src_ptr[i]=qs; slots[i].type=T_Q4_0S_PSY; slots[i].nbytes=(u32)(ne_arr[i]/256*132); src_sz[i]=slots[i].nbytes; }
    } else if(g_force_q4s && is_weight_role(slots[i].role) && slots[i].type!=T_Q4_0S && rows256){
      u8 *qs=convert_tensor_q4_0s(src_ptr[i], slots[i].type, ne_arr[i]);
      if(qs){ if(conv_ptr[i]) free(conv_ptr[i]); conv_ptr[i]=qs; src_ptr[i]=qs; slots[i].type=T_Q4_0S; slots[i].nbytes=(u32)(ne_arr[i]/256*130); src_sz[i]=slots[i].nbytes; }
    }
    if(conv && rl%32==0 && slots[i].type!=T_Q4_0S && slots[i].type!=T_Q4_0S_PSY && slots[i].type!=T_Q4_VVC){
      f32 *imp=NULL; /* imatrix: E[x²] de la entrada de esta matriz (columna = elemento de fila) */
      if(ex && ex->imat && slots[i].layer!=0xFFFF && (i32)slots[i].layer<c.n_layers){
        const i32 nq=c.n_heads*c.head_dim; int which=-1; u64 want=0;
        switch(slots[i].role){
          case R_ATTN_Q: case R_ATTN_K: case R_ATTN_V: which=IMAT_ATTN; want=(u64)c.dim; break;
          case R_ATTN_O: which=IMAT_O; want=(u64)nq; break;
          case R_FFN_GATE: case R_FFN_UP: which=IMAT_FFN; want=(u64)c.dim; break;
          case R_FFN_DOWN: which=IMAT_DOWN; want=(u64)c.hidden_dim; break;
          default: break;
        }
        if(which>=0 && rl==want && (imp=malloc(rl*sizeof(f32)))){
          const double *src_im=ex->imat+imat_off(c.dim,nq,c.hidden_dim,(i32)slots[i].layer,which);
          for(u64 j=0;j<rl;j++) imp[j]=(f32)src_im[j];
        }
      }
      u8 *q4=convert_tensor_q4_0_imp(src_ptr[i], slots[i].type, ne_arr[i], imp, rl);
      free(imp);
      if(q4){ conv_ptr[i]=q4; src_ptr[i]=q4; slots[i].type=T_Q4_0; slots[i].nbytes=(u32)(ne_arr[i]/32*18); src_sz[i]=slots[i].nbytes; }
    }
  }
  /* ── criba del head: T + W'' partida en criba/cola (ver headscreen.c) ── */
  if(ex && ex->head_r>0){
    i32 hr=ex->head_r;
    if(head_i<0 || c.vocab<=0 || c.dim%32 || hr%32 || hr<32 || hr>=c.dim
       || c.dim%(i32)ggml_block_size(hsrc.type) || ne_arr[head_i]<(u64)c.vocab*(u64)c.dim){
      fprintf(stderr,"fast-head: head not eligible (dim=%d r=%d) - skipped\n",c.dim,hr);
    } else {
      u32 qt = slots[head_i].type==T_Q8_0 ? T_Q8_0 : T_Q4_0;
      f32 *T=NULL; u8 *ws=NULL,*wt=NULL; u64 wsb=0,wtb=0;
      fprintf(stderr,"fast-head: rotating %d x %d head (r=%d, %s)%s...\n",c.vocab,c.dim,hr,
        qt==T_Q8_0?"Q8_0":"Q4_0",ex->head_cov?"":" WITHOUT calibration");
      if(hs_build(head_src_row,&hsrc,c.vocab,c.dim,ex->head_cov,hr,qt,&T,&ws,&wsb,&wt,&wtb)){
        fprintf(stderr,"fast-head: build failed - packing without it\n");
      } else {
        struct { u8 role; u8 type; u8 *p; u64 nb; } add[3]={
          {R_HEAD_ROT,T_F32,(u8*)T,(u64)c.dim*(u64)c.dim*4u},
          {R_HEAD_SCR,(u8)qt,ws,wsb},{R_HEAD_TAIL,(u8)qt,wt,wtb}};
        for(int a=0;a<3;a++){
          slots[ns].role=add[a].role; slots[ns].layer=0xFFFF; slots[ns].type=add[a].type;
          slots[ns].nbytes=(u32)add[a].nb; src_ptr[ns]=add[a].p; src_sz[ns]=(u32)add[a].nb;
          conv_ptr[ns]=add[a].p; ne_arr[ns]=0; ns++;
        }
        fprintf(stderr,"fast-head: +%.1f MB on disk; per token %.1f MB -> ~%.1f MB\n",
          (double)(wsb+wtb+(u64)c.dim*c.dim*4u)/1048576.0,
          (double)slots[head_i].nbytes/1048576.0,
          (double)(wsb+(u64)c.dim*c.dim*4u+(u64)HS_NCAND_DEFAULT*(wtb/(u64)c.vocab))/1048576.0);
      }
    }
  }
  u64 cursor=g2bx_layout_slots(slots,ns); u64 data_size=cursor;
  FILE *o=fopen(out_path,"w+b"); if(!o){ free(slots); free(src_ptr); free(src_sz); free(ne_arr); free(conv_ptr); gguf_free(&g); return -1; }
  u8 disk_flags = (u8)(flags & ~F_KV_Q8); /* F_KV_Q8 runtime, no on-disk */
  int wr=1;
  if(g2bx_write_header(o,arch,disk_flags,&c,slots,ns)) wr=0;
  if(!wr || g2bx_write_blob(o,slots,ns,src_ptr,src_sz,data_size)) wr=0;
  Tokenizer tk; if(tok_from_gguf(&g,&tk)==0){ tok_write_section(o,&tk); fprintf(stderr,"  tokenizer: %d tokens, %d merges (bos=%d eos=%d)\n",tk.n,tk.nmerges,tk.bos,tk.eos); tok_free(&tk); } else fprintf(stderr,"  tokenizer: unavailable\n");
  if(g2bx_write_footer(o)) wr=0;
  fclose(o);
  if(!wr){ fprintf(stderr,"g2bx: write error on %s (disk full?)\n",out_path); }
  fprintf(stderr,"g2bx pack -> %s\n  arch=%u flags=0x%02x layers=%d dim=%d head_dim=%d kv=%d vocab=%d\n  slots=%u weight_bytes=%llu (GGUF was %llu)\n  rope_theta=%.0f qk_norm=%s tie_embd=%s\n",out_path,arch,flags,c.n_layers,c.dim,c.head_dim,c.n_kv_heads,c.vocab,ns,(unsigned long long)data_size,(unsigned long long)g.size,c.rope_theta,(flags&F_QK_NORM)?"yes":"no",(flags&F_TIE_EMBD)?"yes":"no");
  free(slots); free(src_ptr); free(src_sz); free(ne_arr); for(u32 i=0;i<ns;i++) if(conv_ptr[i]) free(conv_ptr[i]); free(conv_ptr); gguf_free(&g); return wr?0:-1;
}
int g2bx_info(const char *path){
  FILE *f=fopen(path,"rb"); if(!f){ fprintf(stderr,"g2bx: cannot open %s\n",path); return -1; }
  G2bxHeader h;
  int hrc=g2bx_read_header(f,&h);
  if(hrc==-2){ fprintf(stderr,"g2bx: unsupported version %u (max %u)\n",h.ver,G2BX_VER_MAX); fclose(f); return -1; }
  if(hrc==-3){ fprintf(stderr,"g2bx: checksum mismatch (file corrupt or truncated)\n"); fclose(f); return -1; }
  if(hrc){ fprintf(stderr,"g2bx: invalid header\n"); fclose(f); return -1; }
  u16 ver=h.ver; u8 arch=h.arch, flags=h.flags; ModelCfg c=h.cfg; u32 ns=h.n_slots;
  static const char *an[]={"llama","qwen2","qwen3","lfm2","qwen35"}; printf("G2BX v%u arch=%s flags=0x%02x\n",ver, arch<5?an[arch]:"?",flags);
  printf("  dim=%d hidden=%d layers=%d heads=%d kv=%d head_dim=%d\n",c.dim,c.hidden_dim,c.n_layers,c.n_heads,c.n_kv_heads,c.head_dim);
  printf("  vocab=%d seq=%d eps=%g rope_theta=%.0f\n",c.vocab,c.seq_len,c.eps,c.rope_theta);
  printf("  slots=%u\n",ns); Slot *sl=h.slots;
  static const char *rn[]={"tok_embd","out_norm","output","attn_norm","attn_q","attn_k","attn_v",
    "attn_o","attn_q_norm","attn_k_norm","ffn_norm","ffn_gate","ffn_up","ffn_down",
    "attn_q_bias","attn_k_bias","attn_v_bias","embd_norm","conv_w","conv_in","conv_out",
    "attn_qkv","attn_gate","ssm_a","ssm_dt","ssm_conv1d","ssm_alpha","ssm_beta","ssm_norm","ssm_out",
    "head_rot","head_scr","head_tail"};
  u64 total=0; for(u32 i=0;i<ns;i++){ const char *r=sl[i].role<R_COUNT?rn[sl[i].role]:"?"; if(sl[i].layer==0xFFFF) printf("  [%u] %-12s global type=%u %u B off=%llu\n",i,r,sl[i].type,sl[i].nbytes,(unsigned long long)sl[i].off); else printf("  [%u] %-12s L%-4u type=%u %u B off=%llu\n",i,r,sl[i].layer,sl[i].type,sl[i].nbytes,(unsigned long long)sl[i].off); total+=sl[i].nbytes; }
  printf("weight_bytes=%llu file_data~%llu\n",(unsigned long long)total,(unsigned long long)(ns?sl[ns-1].off+sl[ns-1].nbytes:0)); g2bx_header_free(&h); fclose(f); return 0;
}
int g2bx_read_cfg_gguf(GGUF *g, ModelCfg *c, u8 *arch, u8 *flags){ return read_cfg(g,c,arch,flags); }
