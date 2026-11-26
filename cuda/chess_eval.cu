#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

// One CUDA thread evaluates one legal move. The host (python-chess) owns rules;
// this kernel compares captures, promotions, checks and central activity.
struct Move { int from_sq, to_sq, captured_value, promotion_value, gives_check; };
__global__ void score_moves(const Move* moves, float* scores, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  Move m = moves[i];
  int fx=m.from_sq%8, fy=m.from_sq/8, tx=m.to_sq%8, ty=m.to_sq/8;
  float center = 3.5f - (abs(tx-3)+abs(ty-3))*0.5f;
  float advance = (m.from_sq / 8 == 1 || m.from_sq / 8 == 6) ? 0.15f : 0.0f;
  scores[i] = m.captured_value * 1.0f + m.promotion_value * 0.8f +
              (m.gives_check ? 0.65f : 0.0f) + center * 0.12f + advance;
}
extern "C" int evaluate_moves(const int* packed, float* output, int count, int device) {
  if (count <= 0) return 0;
  if (cudaSetDevice(device) != cudaSuccess) return 1;
  Move *dm=nullptr; float *ds=nullptr;
  if (cudaMalloc(&dm, count*sizeof(Move)) != cudaSuccess) return 2;
  if (cudaMalloc(&ds, count*sizeof(float)) != cudaSuccess) { cudaFree(dm); return 3; }
  Move *host=(Move*)malloc(count*sizeof(Move));
  for(int i=0;i<count;i++) host[i]={packed[i*5],packed[i*5+1],packed[i*5+2],packed[i*5+3],packed[i*5+4]};
  int err=0;
  if(cudaMemcpy(dm,host,count*sizeof(Move),cudaMemcpyHostToDevice)!=cudaSuccess) err=4;
  if(!err) { score_moves<<<(count+127)/128,128>>>(dm,ds,count); if(cudaDeviceSynchronize()!=cudaSuccess) err=5; }
  if(!err && cudaMemcpy(output,ds,count*sizeof(float),cudaMemcpyDeviceToHost)!=cudaSuccess) err=6;
  free(host); cudaFree(dm); cudaFree(ds); return err;
}
