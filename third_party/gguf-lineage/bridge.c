#include <stdlib.h>
#include <stdint.h>
#include <stdarg.h>
#include "ggml-quants.h"
static int blocks[] = {[2]=32,[3]=32,[6]=32,[7]=32,[8]=32,[10]=256,[11]=256,[12]=256,[13]=256,[14]=256,[16]=256,[17]=256,[18]=256,[19]=256,[20]=32,[21]=256,[22]=256,[23]=256,[29]=256};
static int widths[] = {[2]=18,[3]=20,[6]=22,[7]=24,[8]=34,[10]=84,[11]=110,[12]=144,[13]=176,[14]=210,[16]=66,[17]=74,[18]=98,[19]=50,[20]=18,[21]=110,[22]=82,[23]=136,[29]=56};
_Noreturn void ggml_abort(const char *file,int line,const char *format,...){__builtin_trap();}
size_t ggml_row_size(enum ggml_type t,int64_t n){if(t<0||t>=30||!blocks[t]||n%blocks[t])__builtin_trap();return n/blocks[t]*widths[t];}
int kernel_abi(void){return 1;}
int encode(int t,const float *x,void *out,int rows,int cols,const float *weights,int reference){
 if(t<0||t>=30||!blocks[t]||rows<=0||cols<=0||cols%blocks[t]||(int64_t)rows*cols>4194304)return -1;
 if(reference){switch(t){
 #define REF(T,ID) case ID: quantize_row_##T##_ref(x,out,(int64_t)rows*cols);return rows*ggml_row_size(t,cols);
 REF(q4_0,2) REF(q4_1,3) REF(q5_0,6) REF(q5_1,7) REF(q8_0,8) REF(q2_K,10) REF(q3_K,11) REF(q4_K,12) REF(q5_K,13) REF(q6_K,14) REF(iq4_nl,20)
 default:return -1;}}
 if((t==16||t==17||t==19||t==22||t==29)&&!weights)return -2;
 if(t==16||t==17||t==19||t==22||t==29)iq2xs_init_impl(t);
 if(t==18)iq3xs_init_impl(256);if(t==21)iq3xs_init_impl(512);
 switch(t){
 #define QUANT(T,ID) case ID:return quantize_##T(x,out,rows,cols,weights);
 QUANT(q4_0,2) QUANT(q4_1,3) QUANT(q5_0,6) QUANT(q5_1,7) QUANT(q8_0,8) QUANT(q2_K,10) QUANT(q3_K,11) QUANT(q4_K,12) QUANT(q5_K,13) QUANT(q6_K,14) QUANT(iq2_xxs,16) QUANT(iq2_xs,17) QUANT(iq3_xxs,18) QUANT(iq1_s,19) QUANT(iq4_nl,20) QUANT(iq3_s,21) QUANT(iq2_s,22) QUANT(iq4_xs,23) QUANT(iq1_m,29)
 default:return -1;}
}
