/*
 * LD_PRELOAD interposer for cudaMemcpy
 *
 * Intercepts cudaMemcpy to avoid legacy stream 0 operations that conflict
 * with CUDA graph capture (TRT inference under EventBasedScheduler).
 *
 * Two cases handled:
 * 1. H2D to pinned host memory: replaced with plain memcpy (host-to-host)
 * 2. H2D to device memory: replaced with cudaMemcpyAsync on a thread-local
 *    non-blocking stream + cudaStreamSynchronize. Avoids stream 0 dependency
 *    that conflicts with CUDA graph capture on parallel threads.
 *
 * Build:
 *   gcc -shared -fPIC -o libcudamemcpy_interposer.so cudamemcpy_interposer.c -ldl -lpthread
 *
 * Usage:
 *   LD_PRELOAD=/path/to/libcudamemcpy_interposer.so ./app
 */

#define _GNU_SOURCE
#include <dlfcn.h>
#include <string.h>
#include <stdio.h>
#include <pthread.h>

/* CUDA types — avoid including cuda_runtime.h to prevent symbol conflicts */
typedef int cudaError_t;
typedef void* cudaStream_t;

enum cudaMemcpyKind_e {
    CUDA_MEMCPY_H2H = 0,
    CUDA_MEMCPY_H2D = 1,
    CUDA_MEMCPY_D2H = 2,
    CUDA_MEMCPY_D2D = 3,
    CUDA_MEMCPY_DEFAULT = 4
};

/* cudaMemoryType values */
enum {
    CUDA_MEMTYPE_UNREGISTERED = 0,
    CUDA_MEMTYPE_HOST = 1,
    CUDA_MEMTYPE_DEVICE = 2,
    CUDA_MEMTYPE_MANAGED = 3
};

/* cudaStreamNonBlocking flag */
#define CUDA_STREAM_NON_BLOCKING 0x01

/* Minimal cudaPointerAttributes struct (CUDA 12.x layout) */
struct cudaPointerAttributes_s {
    int type;           /* cudaMemoryType */
    int device;
    void* devicePointer;
    void* hostPointer;
};

typedef cudaError_t (*cudaMemcpy_fn)(void*, const void*, size_t, int);
typedef cudaError_t (*cudaMemcpyAsync_fn)(void*, const void*, size_t, int, cudaStream_t);
typedef cudaError_t (*cudaStreamCreateWithFlags_fn)(cudaStream_t*, unsigned int);
typedef cudaError_t (*cudaStreamSynchronize_fn)(cudaStream_t);
typedef cudaError_t (*cudaPointerGetAttributes_fn)(struct cudaPointerAttributes_s*, const void*);
typedef cudaError_t (*cudaGetLastError_fn)(void);

static cudaMemcpy_fn real_cudaMemcpy = NULL;
static cudaMemcpyAsync_fn real_cudaMemcpyAsync = NULL;
static cudaStreamCreateWithFlags_fn real_cudaStreamCreateWithFlags = NULL;
static cudaStreamSynchronize_fn real_cudaStreamSynchronize = NULL;
static cudaPointerGetAttributes_fn real_getAttrs = NULL;
static cudaGetLastError_fn real_getLastError = NULL;

/* Thread-local non-blocking stream for H2D copies */
static __thread cudaStream_t tls_stream = NULL;
static __thread int tls_stream_initialized = 0;

static void init_functions(void) {
    real_cudaMemcpy = (cudaMemcpy_fn)dlsym(RTLD_NEXT, "cudaMemcpy");
    real_cudaMemcpyAsync = (cudaMemcpyAsync_fn)dlsym(RTLD_NEXT, "cudaMemcpyAsync");
    real_cudaStreamCreateWithFlags = (cudaStreamCreateWithFlags_fn)dlsym(RTLD_NEXT, "cudaStreamCreateWithFlags");
    real_cudaStreamSynchronize = (cudaStreamSynchronize_fn)dlsym(RTLD_NEXT, "cudaStreamSynchronize");
    real_getAttrs = (cudaPointerGetAttributes_fn)dlsym(RTLD_NEXT, "cudaPointerGetAttributes");
    real_getLastError = (cudaGetLastError_fn)dlsym(RTLD_NEXT, "cudaGetLastError");
}

static cudaStream_t get_tls_stream(void) {
    if (!tls_stream_initialized) {
        if (real_cudaStreamCreateWithFlags) {
            real_cudaStreamCreateWithFlags(&tls_stream, CUDA_STREAM_NON_BLOCKING);
        }
        tls_stream_initialized = 1;
    }
    return tls_stream;
}

cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, int kind) {
    if (!real_cudaMemcpy) {
        init_functions();
    }

    if (kind == CUDA_MEMCPY_H2D && real_getAttrs) {
        struct cudaPointerAttributes_s attrs;
        memset(&attrs, 0, sizeof(attrs));
        cudaError_t err = real_getAttrs(&attrs, dst);

        if (err == 0 && attrs.type == CUDA_MEMTYPE_HOST) {
            /* Case 1: Destination is pinned host memory — use plain memcpy */
            memcpy(dst, src, count);
            return 0; /* cudaSuccess */
        }

        if (err == 0 && attrs.type == CUDA_MEMTYPE_DEVICE && real_cudaMemcpyAsync) {
            /* Case 2: H2D to device — use async copy on non-blocking stream
             * to avoid legacy stream 0 dependency (conflicts with CUDA graph capture) */
            cudaStream_t stream = get_tls_stream();
            if (stream) {
                cudaError_t ret = real_cudaMemcpyAsync(dst, src, count, kind, stream);
                if (ret == 0) {
                    real_cudaStreamSynchronize(stream);
                }
                return ret;
            }
        }

        /* Clear any error from cudaPointerGetAttributes on unregistered memory */
        if (err != 0 && real_getLastError) {
            real_getLastError();
        }
    }

    return real_cudaMemcpy(dst, src, count, kind);
}
