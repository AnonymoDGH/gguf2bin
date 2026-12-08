/* g2b.h — gguf2bin2: formato propio G2BX + runtime optimizado (Qwen3/Llama) (ver version.h) */
#ifndef G2B_H
#define G2B_H
#include "version.h"
#include "os_mm.h"
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <assert.h>

typedef uint8_t  u8;  typedef uint16_t u16; typedef uint32_t u32; typedef uint64_t u64;
typedef int8_t   i8;  typedef int16_t  i16; typedef int32_t  i32; typedef int64_t  i64;
typedef float    f32;

#define G2BX_MAGIC "G2BX"
#define G2BX_VER   3u
#define G2BX_VER_MAX 3u
#define G2BX_CFG_V1 40 /* bytes de ModelCfg en v1 */
#define ALIGN64(x) (((x)+63ull)&~63ull)

#if defined(__AVX2__)
#include <immintrin.h>
/* Reducción horizontal de 8 floats (antes copiada 4+ veces en l3/l5). */
static inline f32 hsum_ps(__m256 v){
  __m128 lo=_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
  lo=_mm_add_ps(lo,_mm_movehl_ps(lo,lo));
  lo=_mm_add_ss(lo,_mm_shuffle_ps(lo,lo,1));
  return _mm_cvtss_f32(lo);
}
#endif

enum {
  T_F32=0, T_F16=1, T_Q4_0=2, T_Q4_1=3, T_Q5_0=6, T_Q5_1=7,
  T_Q8_0=8, T_Q8_1=9, T_Q2_K=10, T_Q3_K=11, T_Q4_K=12, T_Q5_K=13, T_Q6_K=14, T_Q8_K=15,
  /* IDs GGUF reales (ggml.h): los IQ estaban desalineados */
  T_IQ2_XXS=16, T_IQ2_XS=17, T_IQ3_XXS=18, T_IQ1_S=19, T_IQ4_NL=20,
  T_IQ3_S=21, T_IQ2_S=22, T_IQ4_XS=23, T_F64=28,
  T_IQ1_M=29, T_BF16=30,
  /* GGUF nativos sin kernels: el packer los rechaza (nunca llegan a slots) */
  T_I8=24, T_I16=25, T_I32=26, T_I64=27,
  /* Tipos internos: desde G2BX v3 viven en 0x80+ para no colisionar con
   * futuros IDs GGUF. En v1/v2 se escribieron como 25/26/27: el reader los
   * normaliza al cargar (ver g2bx_io.c). */
  T_Q4_0S=0x80 /* fp16 compartida por 256 */,
  T_Q4_0S_PSY=0x81 /* psicoacústico: 2 escalas por 256 (baja/alta freq) 132B */,
  T_Q4_VVC=0x82 /* VVC-intra: predicción vertical inter-fila + residuo 3-bit */,
  T_Q4_0S_LEGACY=25, T_Q4_0S_PSY_LEGACY=26, T_Q4_VVC_LEGACY=27
};
enum { ARCH_LLAMA=0, ARCH_QWEN2=1, ARCH_QWEN3=2, ARCH_LFM2=3, ARCH_QWEN35=4 };
enum { F_TIE_EMBD=1u<<0, F_QK_NORM=1u<<1, F_MMAP=1u<<2, F_KV_Q8=1u<<3 /* runtime KV cache cuantizado Q8_0 (no on-disk) */ };
enum {
  R_TOK_EMBD=0, R_OUT_NORM, R_OUTPUT,
  R_ATTN_NORM, R_ATTN_Q, R_ATTN_K, R_ATTN_V, R_ATTN_O, R_ATTN_Q_NORM, R_ATTN_K_NORM,
  R_FFN_NORM, R_FFN_GATE, R_FFN_UP, R_FFN_DOWN,
  R_ATTN_Q_BIAS, R_ATTN_K_BIAS, R_ATTN_V_BIAS, /* Qwen2.5 attention biases (añadidos al final: no rompe roles existentes) */
  R_EMBD_NORM,   /* LFM2: norm tras el embedding */
  R_CONV_W,      /* LFM2 shortconv: peso depthwise [kernel,channels] F32 */
  R_CONV_IN,     /* LFM2 shortconv: proyección entrada (3*dim) */
  R_CONV_OUT,    /* LFM2 shortconv: proyección salida */
  /* qwen35 híbrido (GDN + atención completa cada N capas) */
  R_ATTN_QKV,    /* qkv fusionado de la capa lineal (gated delta net) */
  R_ATTN_GATE,   /* z gate de la capa lineal / gate sigmoide de la atención completa */
  R_SSM_A,       /* -exp(A_log), vector [dt_rank] */
  R_SSM_DT,      /* dt bias [dt_rank] */
  R_SSM_CONV,    /* conv1d depthwise [d_conv, conv_dim] F32 */
  R_SSM_ALPHA,   /* proj alpha [dim, dt_rank] */
  R_SSM_BETA,    /* proj beta [dim, dt_rank] */
  R_SSM_NORM,    /* rmsnorm gated [head_v_dim] */
  R_SSM_OUT,     /* out_proj [value_dim, dim] */
  /* criba del head (v5.2, ver headscreen.c). Opcionales: un lector antiguo los
   * ignora (role >= su R_COUNT) y usa el head completo de siempre. */
  R_HEAD_ROT,    /* T [dim, dim] F32: h' = T·h */
  R_HEAD_SCR,    /* W''[:, :r]  [vocab, r]      Q4_0/Q8_0 */
  R_HEAD_TAIL,   /* W''[:, r:]  [vocab, dim-r]  mismo tipo */
  R_COUNT
};

typedef struct { char *name; u32 n_dims; u64 *dims; u32 type; u64 offset; } GTensor;
typedef struct {
  u8 *data; size_t size; u32 version; u64 n_tensors, alignment, data_off; GTensor *t;
  u8 own_data; /* 1=malloc (free), 2=mmap (unmap) */
  OsMap map;   /* vista + handles del mmap (Fase 2: cero #ifdef fuera de os_mm) */
} GGUF;

int gguf_load(const char *path, GGUF *g); void gguf_free(GGUF *g);
int gguf_load_mem(const u8 *data, size_t size, GGUF *g); /* fuzzing/bindings */
u8 *gguf_tensor_ptr(GGUF *g, GTensor *t); GTensor *gguf_by_name(GGUF *g, const char *name);
i64 gguf_meta_i64(GGUF *g, const char *key); f32 gguf_meta_f32(GGUF *g, const char *key);
int gguf_meta_str(GGUF *g, const char *key, char *out, i32 outsz);
int gguf_meta_strarr(GGUF *g, const char *key, char ***out, u64 *n);
u64 gguf_meta_arr_len(GGUF *g, const char *key);

u64 ggml_block_size(u32 type); u64 ggml_type_bytes(u32 type); u64 ggml_type_size(u32 type, u64 ne);
f32 half_to_float(u16 h); void gguf_dequant(u32 type, u8 *src, f32 *out, u64 ne);
void matmul_q4_0(f32 *out, const f32 *x, const u8 *w, i32 n, i32 d);
void matmul_q8_0(f32 *out, const f32 *x, const u8 *w, i32 n, i32 d);
void matmul_q(f32 *out, f32 *x, u8 *w, u32 type, i32 n, i32 d, f32 *row);
void matmul_q_rows(f32 *out, const f32 *x, const u8 *w, u32 type, i32 n, i32 r0, i32 r1);
/* out[k] = fila idx[k] · x  (filas sueltas: recálculo de candidatos de la criba) */
void matmul_q_idx(f32 *out, const f32 *x, const u8 *w, u32 type, i32 n, const i32 *idx, i32 nidx);
void matmul_q_b(f32 *out, const f32 *x, u8 *w, u32 type, i32 n, i32 d, i32 B); /* out[B*d] */
void matmul(f32 *xout, f32 *x, f32 *w, i32 n, i32 d);
/* Kernels con tipo (para la tabla de dispatch y sus tests). Solo AVX2 salvo
 * q4_0/q8_0 (tienen fallback escalar con el mismo nombre). */
void matmul_q4_0s(f32 *out, const f32 *x, const u8 *w, i32 n, i32 d);
void matmul_q4_0s_psy(f32 *out, const f32 *x, const u8 *w, i32 n, i32 d);
void matmul_q4_vvc(f32 *out, const f32 *x, const u8 *w, i32 n, i32 d);
void matmul_iq1_s(f32 *out, const f32 *x, const u8 *w, i32 n, i32 d);
void matmul_q3_K(f32 *out, const f32 *x, const u8 *w, i32 n, i32 d);
void matmul_q4_0_b(f32 *out, const f32 *x, const u8 *w, i32 n, i32 d, i32 B);
void matmul_q8_0_b(f32 *out, const f32 *x, const u8 *w, i32 n, i32 d, i32 B);
void matmul_q4_0s_b(f32 *out, const f32 *x, const u8 *w, i32 n, i32 d, i32 B);
void matmul_q4_0s_psy_b(f32 *out, const f32 *x, const u8 *w, i32 n, i32 d, i32 B);
void matmul_q4_vvc_b(f32 *out, const f32 *x, const u8 *w, i32 n, i32 d, i32 B);
void matmul_iq1_s_b(f32 *out, const f32 *x, const u8 *w, i32 n, i32 d, i32 B);
void matmul_q3_K_b(f32 *out, const f32 *x, const u8 *w, i32 n, i32 d, i32 B);
void matmul_q5_0_b(f32 *out, const f32 *x, const u8 *w, i32 n, i32 d, i32 B);
void matmul_q4_K_b(f32 *out, const f32 *x, const u8 *w, i32 n, i32 d, i32 B);
void matmul_q6_K_b(f32 *out, const f32 *x, const u8 *w, i32 n, i32 d, i32 B);
/* Tabla de dispatch (l2_codec.c): dec==NULL → bat(...,1); sin entrada → fallback. */
typedef void (*qmat_dec_fn)(f32*, const f32*, const u8*, i32, i32);
typedef void (*qmat_bat_fn)(f32*, const f32*, const u8*, i32, i32, i32);
typedef struct { u32 type; qmat_dec_fn dec; qmat_bat_fn bat; } QMatDispatch;
const QMatDispatch *qmat_lookup(u32 type);
u64  row_stride(u32 type, i32 n);
void q8_dequant_row_avx2(const u8 *src, f32 *out, i32 n);
void rmsnorm(f32 *o, f32 *x, f32 *w, i32 n, f32 eps);
void softmax(f32 *x, i32 n); void silu(f32 *x, i32 n);
void silu_mul(f32 *gate, const f32 *up, i32 n); /* gate = silu(gate)*up fusionado */
void rope_th_llama(f32 *x, i32 len, i32 pos, i32 head_dim, f32 theta);
void rope_th_neox(f32 *x, i32 len, i32 pos, i32 head_dim, f32 theta);
void qk_rmsnorm(f32 *x, const f32 *w, i32 n_heads, i32 head_dim, f32 eps);
u16 f32_to_half(f32 f);

#pragma pack(push,1)
typedef struct {
  i32 dim, hidden_dim, n_layers, n_heads, n_kv_heads;
  i32 vocab, seq_len, head_dim; f32 eps, rope_theta;
  /* v2 — híbridos SSM (qwen35); en v1 estos bytes no existen (leídos como 0) */
  i32 fa_interval;                 /* atención completa cada N capas; 0 = denso */
  i32 ssm_d_state, ssm_n_group, ssm_dt_rank, ssm_inner, ssm_d_conv;
  i32 n_rot;                       /* dims rotadas por head en atención (0=hd completo) */
} ModelCfg;
typedef struct { u8 role; u16 layer; u8 type; u32 nbytes; u64 off; } Slot;
#pragma pack(pop)

int g2bx_pack(const char *gguf_path, const char *out_path);
int g2bx_pack_ex(const char *gguf_path, const char *out_path, int downq4);
/* Poda estructurada FFN: elimina la fracción `prune` de bloques de neuronas.
   Con calib (de model_collect_stats) usa importancia real; sin ella, proxy |g·u|. */
int g2bx_pack_prune(const char *gguf_path, const char *out_path, int downq4, float prune);
int g2bx_pack_prune_scores(const char *gguf_path, const char *out_path,
                           int downq4, float prune, const f32 *calib);
/* Extras calibrados del pack: poda FFN y/o criba del head (cualquiera puede faltar). */
typedef struct {
  const f32 *ffn_calib;    /* [n_layers x hidden] de model_collect_stats, o NULL */
  const double *head_cov;  /* [dim x dim] E[h hᵀ] de los estados finales, o NULL */
  i32 head_r;              /* columnas de criba (múltiplo de 32); 0 = sin criba */
  const double *imat;      /* E[x²] de entradas por capa (layout IMAT_*), o NULL */
} PackExtras;
/* layout de Model.imat / PackExtras.imat por capa */
static inline i64 imat_stride(i32 dim, i32 nq, i32 hid){ return 2*(i64)dim+nq+hid; }
enum { IMAT_ATTN=0, IMAT_O=1, IMAT_FFN=2, IMAT_DOWN=3 };
static inline i64 imat_off(i32 dim, i32 nq, i32 hid, i32 L, int which){
  i64 o = which==IMAT_ATTN?0 : which==IMAT_O?dim : which==IMAT_FFN?(i64)dim+nq : 2*(i64)dim+nq;
  return (i64)L*imat_stride(dim,nq,hid)+o;
}
int g2bx_pack_full(const char *gguf_path, const char *out_path,
                   int downq4, float prune, const PackExtras *ex);
void q4_0_quant_block(const f32 *x32, u8 *dst18); /* cuantizador Q4_0 del packer */
void q4_0_quant_block_w(const f32 *x32, const f32 *imp32, u8 *dst18); /* ponderado por importancia */
void g2bx_set_q4s(int v);
void g2bx_set_q4s_psy(int v);
void g2bx_set_q4vvc(int v);
int vk_init(void); void vkinfo_cmd(void); int vk_device_ok(void);
const char *vk_device_name(void); u64 vk_vram(void);
int vk_head_upload(const u8 *weights, i32 n, i32 rows); int vk_head_pipeline(void); void vk_head_run(const f32 *x, f32 *logits); int vk_head_ready(void);
int g2bx_info(const char *path);

/* ── Criba del head (headscreen.c) ── */
typedef struct {
  i32 dim, vocab, r, ncand, cap;  /* r columnas de criba; ncand candidatos a recalcular */
  const f32 *T;                   /* [dim][dim]: h' = T·h */
  const u8 *ws, *wt; u32 ts, tt;  /* criba [vocab][r] y cola [vocab][dim-r] + sus tipos */
  f32 *hp, *tail; i32 *idx, *hist; /* scratch propio */
} HeadScreen;
int  hs_init(HeadScreen *hs, i32 dim, i32 vocab, i32 r, const f32 *T,
             const u8 *ws, u32 ts, const u8 *wt, u32 tt, i32 ncand);
void hs_free(HeadScreen *hs);
void hs_logits(HeadScreen *hs, const f32 *x, f32 *logits);
/* Fila i del head original en F32 (debe ser reentrante: se llama desde varios hilos). */
typedef int (*hs_row_fn)(void *ud, i32 row, f32 *out);
/* Calcula T y W'' cuantizada (qtype T_Q4_0|T_Q8_0). Ch = E[h hᵀ] [dim x dim] o NULL
 * (sin calibrar: PCA simple, criba mucho peor). Salidas con malloc. 0 = ok. */
int hs_build(hs_row_fn get, void *ud, i32 vocab, i32 dim, const double *Ch, i32 r, u32 qtype,
             f32 **T_out, u8 **ws_out, u64 *ws_bytes, u8 **wt_out, u64 *wt_bytes);
/* Autovalores/vectores de M simétrica n×n: w descendente, M[k*n..] = vector k. */
int sym_eig(double *M, i32 n, double *w);
#define HS_NCAND_DEFAULT 4096

/* ── Memoria de correcciones (memory.c / learn.c) ── */
#define MEM_K 32        /* apuntes vecinos que se combinan por token */
#define MEM_WT_ONE 16   /* peso u8 de un apunte recién creado (los repasos lo suben) */
typedef struct { f32 d2; i32 idx; } MemHit;
typedef struct {
  i32 kd, n, cap, dim, vocab;   /* dims de clave, apuntes, y el modelo al que pertenece */
  f32 c, tau, kscale;           /* confianza en el modelo, ancho del kernel, escala int8 */
  i8 *keys; i32 *kn, *val; u8 *wt;
  f32 *dist; i8 *q;             /* scratch */
} CorrMem;
int  mem_init(CorrMem *M, i32 kd, i32 dim, i32 vocab);
void mem_free(CorrMem *M);
void mem_fit_scale(CorrMem *M, const f32 *hp_rows, i32 n);
int  mem_add(CorrMem *M, const f32 *hp, i32 y);
i32  mem_knn(CorrMem *M, const f32 *hp, MemHit *hit);
f32  mem_mix(CorrMem *M, const f32 *hp, f32 *logits, const MemHit *hit, i32 nk);
int  mem_save(const CorrMem *M, const char *path);
int  mem_load(CorrMem *M, const char *path, i32 dim, i32 vocab);

typedef struct SHash SHash;
typedef struct {
  char **tok; i32 n; i32 bos, eos, unk;
  SHash *vocab; SHash *merges; char **mergestr; i32 nmerges;
} Tokenizer;

int tok_from_gguf(GGUF *g, Tokenizer *t);
int tok_read_section(FILE *f, Tokenizer *t);
int tok_write_section(FILE *f, Tokenizer *t);
void tok_free(Tokenizer *t);
i32 tok_encode(Tokenizer *t, const char *text, i32 **out_ids);
char *tok_decode(Tokenizer *t, const i32 *ids, i32 n);
i32 tok_id(Tokenizer *t, const char *s);

typedef struct {
  ModelCfg c; u8 arch, flags;
  Slot *slots; u32 n_slots;
  u8 *data; size_t data_size;
  Slot **ix_global; Slot ***ix_layer;
  f32 *kcache, *vcache, *buf; /* F32 KV + runtime scratch */
  size_t buf_floats;            /* capacidad de buf en floats (asserts de carve) */
  u8  *kcq, *vcq;             /* KV cuantizado Q8_0 (cuando F_KV_Q8) */
  i32 ctx;                    /* contexto efectivo en runtime (<= c.seq_len) */
  u8 no_kv_q8;                /* geometría incompatible con KV Q8 (head_dim%32) */
  f32 *conv_state;            /* LFM2/qwen35: estado conv por capa */
  f32 *ssm_st;                /* qwen35: estado recurrente GDN [n_recr][nv][dv][dv] */
  size_t conv_state_n, ssm_st_n; /* floats de conv_state/ssm_st (reset en pos 0) */
  /* ShortGPT: salto de bloques redundantes */
  HeadScreen hs; u8 hs_on;    /* criba del head si el archivo trae los slots R_HEAD_* */
  CorrMem *mem;               /* memoria de correcciones cargada (o NULL) */
  u8 *skip_layer;             /* [n_layers] 1=omitir bloque completo */
  f32 *bi_pre, *bi_post;      /* scratch dim para medir Block Influence */
  f32 *bi_dot, *bi_n2, *bi_n2p; /* acumuladores [n_layers]: dot(pre,post), |post|², |pre|² */
  u8 collect_bi;
  /* recolección de estadísticas FFN para poda calibrada */
  u8 collect_stats;
  f32 *ffn_stats;             /* [n_layers x hidden]: Σ|silu(g)·u| por neurona */
  /* importancia de entradas para la cuantización (imatrix): Σx² por columna de
   * cada matmul, por capa: [attn_in dim | o_in nq | ffn_in dim | down_in hid] */
  double *imat; i64 imat_ntok;
  /* MV/BVH removed in Phase 7; measurements in docs/ROADMAP_PERF.md. */
  /* LoRA inference (apply/save/load). El "entrenamiento" CYBER-mRNA vive en
   * experimental/cyber-mrna (búsqueda estocástica, NO gradiente; ver README). */
  i32 lora_r; f32 **loraA_q, **loraB_q, **loraA_v, **loraB_v, **loraA_gate, **loraB_gate;
  f32 **loraM_q, **loraM_v, **loraM_gate; /* escala por-salida (init 1.0) */
  f32 **galore_m, **galore_v; /* momento low-rank del optimizador experimental */
  /* buffers del prefill batcheado ([B][...]) */
  i32 pf_B;
  f32 *pf_pool; /* base única del pool (lo único que se libera) */
  f32 *pf_x, *pf_xb, *pf_hb, *pf_hb2, *pf_q, *pf_k, *pf_v, *pf_att;
  f32 *pf_states; /* opcional, del llamador: [ctx][dim]; el prefill deja ahí el estado final de cada posición */
  Tokenizer *tok;
  u8 own_data;
  u8 use_mmap; /* runtime only; not part of on-disk flags */
  /* KV respaldada en archivo (swap) — p.ej. usar D: como RAM */
  u8 use_swap;
  OsMap swapmap;     /* vista RW del archivo KV */
  char *swap_path;
  char *src_path; /* G2BX realmente mapeado (puede ser cache .gguf.g2bx) */
  /* mmap state (when use_mmap) */
  OsMap wmap;        /* vista RO del blob de pesos */
} Model;

int model_load_g2bx(const char *path, Model *m);
/* Estimación de RAM sin Model (g2b_info): misma fórmula que model_est_ram. */
u64 model_est_ram_cfg(const ModelCfg *c, int fa_interval, int kv_q8, int ctx,
                      int pf_B, u64 tok_bytes);

/* ── Split l5 (Fase 3): constantes y helpers compartidos entre
 * model.c/kv.c/forward_*.c. Ninguno es API pública. ── */
#define G2BX_PF_B 16   /* tokens por chunk del prefill batcheado */
#define HY_NV_MAX 256  /* tope de arrays beta_v/g_v/dtb/av del híbrido (stack) */

/* Scratch del forward denso/LFM2 tallado sobre m->buf (A25: con asserts). */
typedef struct { f32 *x,*xb,*xb2,*hb,*hb2,*q,*k,*v,*att,*row; } FwdScratch;
static inline void fwd_scratch_dense(const Model *m, FwdScratch *s){
  const ModelCfg *c=&m->c;
  i32 dim=c->dim, hid=c->hidden_dim;
  i32 nq=c->n_heads*c->head_dim, nkv=c->n_kv_heads*c->head_dim;
  i32 ctx=m->ctx>0?m->ctx:c->seq_len;
  i32 maxn=dim>hid?dim:hid; if(c->vocab>maxn) maxn=c->vocab;
  if(m->arch==ARCH_LFM2 && 3*dim>maxn) maxn=3*dim;
  s->x=m->buf; s->xb=s->x+dim; s->xb2=s->xb+dim; s->hb=s->xb2+dim; s->hb2=s->hb+hid;
  s->q=s->hb2+hid; s->k=s->q+nq; s->v=s->k+nkv; s->att=s->v+nkv;
  s->row=s->att+(size_t)c->n_heads*ctx;
  assert((size_t)(s->row+maxn-m->buf) <= m->buf_floats);
}

/* runtime KV + alloc (kv.c) */
void free_rt(Model *m);
int alloc_rt(Model *m, i32 ctx);
/* Pone a cero el estado recurrente (LFM2 conv / qwen35 GDN). Lo llaman los
 * forwards recurrentes en pos==0: una secuencia nueva no hereda la anterior. */
void rt_reset_state(Model *m);
int kv_is_q8(const Model *m);
size_t kv_q8_rowsize(i32 nkv);
i32 kv_nlayers(const Model *m);
void kv_store(Model *m, i32 layer, i32 pos, const f32 *k, const f32 *v);
void kv_key_row_h(Model *m, i32 layer, i32 pos, i32 kvh, f32 *out);
void kv_val_row_h(Model *m, i32 layer, i32 pos, i32 kvh, f32 *out);
void tls_kv_ensure(i32 hd);
#if defined(_OPENMP)
extern __thread f32 *tls_krow, *tls_vrow; extern __thread i32 tls_cap;
#else
extern f32 *tls_krow, *tls_vrow; extern i32 tls_cap;
#endif
/* helpers de forward compartidos (forward_dense.c) */
void load_vec_f32(Model *m, Slot *s, f32 *dst, i32 n);
void apply_rope(Model *m, f32 *x, i32 len, i32 pos, i32 head_dim, f32 theta);
int require_slot(Slot *s, const char *what, i32 layer);
f32 dot_hd(const f32 *a, const f32 *b, i32 n);
void fma_hd(f32 *dst, const f32 *src, f32 scale, i32 n);
void mv_update(Model *m, i32 token, int hit);
u32 mv_hash(i32 token);
int mv_tunable_skip(Model *m, i32 L, i32 pos, i32 token);
void forward_lfm2(Model *m, i32 token, i32 pos, f32 *logits, int want_logits);
int forward_hybrid(Model *m, i32 token, i32 pos, f32 *logits, int want_logits);
/* ── Dual band CPU+GPU: worker Vulkan en proceso hijo (a prueba de drivers rotos) ── */
int  vk_worker_main(int argc, char **argv);          /* modo --gpu-worker (proceso hijo) */
int  vk_dual_start(Model *m, const char *model_path); /* arranca worker (--gpu) */
void vk_dual_stop(void);
int  vk_dual_active(void);
/* Devuelve 1 si calculó los logits completos (GPU rango + CPU resto), 0 si no hay GPU. */
int  vk_head_dual(f32 *logits, const f32 *x, const u8 *w, u32 type, i32 n, i32 vocab);
int model_load_gguf(const char *path, Model *m);
void model_free(Model *m);
int model_set_ctx(Model *m, i32 ctx);
u64 model_kv_bytes(Model *m, int q8);
u64 model_est_ram(Model *m);
void model_ram_report(Model *m);
int model_auto_budget(Model *m, u64 max_ram);
int model_enable_swap(Model *m, const char *path);
void model_forward(Model *m, i32 token, i32 pos, f32 *logits);
void model_forward_ex(Model *m, i32 token, i32 pos, f32 *logits, int want_logits);
/* Prefill batcheado: procesa tos[0..n) desde posición pos0; logits solo del último. */
int model_prefill(Model *m, const i32 *toks, i32 n, i32 pos0, f32 *last_logits);
/* Calibración para poda: acumula Σ|silu(g)·u| por neurona sobre tokens. */
int model_collect_stats(Model *m, const i32 *toks, i32 n);
void model_free_stats(Model *m);
int model_collect_imatrix(Model *m, const i32 *toks, i32 n); /* acumula en m->imat (prefill) */
/* ShortGPT: mide Block Influence por capa y marca las `ndrop` menos influyentes. */
int model_autodrop(Model *m, const i32 *toks, i32 n, int ndrop);
/* Head: logits[vocab] desde el estado final normalizado x (criba si está activa,
 * si no dual band GPU, si no matmul completo). -1 si falta el slot de salida. */
int model_head(Model *m, f32 *x, f32 *logits, f32 *row);
/* Candidatos de la criba: 0 = por defecto, <0 = desactivar, >0 = nº. 0 ok. */
int model_set_head_cand(Model *m, i32 ncand);
/* Memoria de correcciones: cargar un .g2bm (necesita modelo --fast-head) / aprender uno. */
int model_load_memory(Model *m, const char *path);
int learn_file(Model *m, const char *data_path, const char *out_path, int passes, int max_examples, int kd);
int learn_eval(Model *m, const char *data_path, const char *mem_path, int max_examples);
/* Estado final normalizado del último forward (entrada del head). Válido tras
 * model_forward_ex aunque want_logits=0; lo usa la calibración de la criba. */
static inline const f32 *model_final_state(const Model *m){ return m->buf; }
u8 *slot_ptr(Model *m, Slot *s);
Slot *slot_get(Model *m, u8 role, i32 layer);
int exp_synth_qwen_tiny(const char *out_path);
/* LoRA inference (src/l8_lora.c). Entrenamiento: experimental/cyber-mrna. */
int cyber_save_lora(Model *m, const char *path);
int cyber_load_lora(Model *m, const char *path);
void lora_add(f32 *out, const f32 *x, const f32 *A, const f32 *B, const f32 *M, int dim, int outdim, int r);

#endif
