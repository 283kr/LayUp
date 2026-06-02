#include "llmc/simd.h"
#include <math.h>
#include <stdio.h>



void gpt2_update_cpu(float *params_memory, uint16_t *grads_memory, float *m_memory, float *v_memory, size_t num_parameters, float learning_rate, float beta1, float beta2, float eps, float weight_decay, int t, float seed, float grad_scale) {
    // printf("Debug: gpt2_update_cpu\n");
    
    // set up variables for bias correction
    float beta1_t = powf(beta1, t);
    float beta2_t = powf(beta2, t);
    float bias_correction1 = 1.0f - beta1_t;
    float bias_correction2 = 1 / sqrtf(1.0f - beta2_t);

    // set up NEON variables
    float32x4_t betta1_4 = SIMD_SET(beta1);
    float32x4_t betta2_4 = SIMD_SET(beta2);
    float32x4_t betta1_minus1_4 = SIMD_SET(1.0f - beta1);
    float32x4_t betta2_minus1_4 = SIMD_SET(1.0f - beta2);
    float32x4_t bias2_sqrt = SIMD_SET(bias_correction2);
    float32x4_t eps_4 = SIMD_SET(eps);
    float step_size = -learning_rate / bias_correction1;
    float32x4_t step_size_4 = SIMD_SET(step_size);
    
    float w_decay = -1 * learning_rate * weight_decay;
    float32x4_t weight_decay_4 = SIMD_SET(w_decay);

    float32x4_t grad_scale_4 = SIMD_SET(grad_scale);
    float32x4_t seed_4 = SIMD_SET(seed);

    // printf("Debug: float *params_memory = %p\n", params_memory);
    // printf("Debug: float *grads_memory = %p\n", grads_memory);
    // printf("Debug: float *m_memory = %p\n", m_memory);
    // printf("Debug: float *v_memory = %p\n", v_memory);
    // printf("Debug: size_t num_parameters = %lu\n", num_parameters);

    // printf("params[0] = %f\n", params_memory[0]);
    // process in parallel using OpenMP
#pragma omp parallel for
    for (size_t i = 0; i < num_parameters; i += SIMD_WIDTH * 8) {
        // printf("Debug: i = %lu\n", i);
        // load gradient, momentum, variance, and parameter values via SIMD

        float32x4_t grad_4[8];
        // simd_load(grad_4, grads_memory + i);
        bf16_simd_load(grad_4, grads_memory + i);
        // printf("Debug: float32x4_t grad_4[8] = %p\n", grad_4);

        // debug grad -----------------------------------
        // if (i == 0) {
        //     // check and print each element of grad_4[0]
        //     float grad_values[32];
        //     simd_store(grad_values, grad_4); // store the vector into a regular array

        //     // print each element
        //     printf("grad_4[0]: %f, %f, %f, %f\n", grad_values[0], grad_values[1], grad_values[2], grad_values[3]);
        // }
        // debug end -----------------------------------

        float32x4_t momentum_4[8];
        simd_load(momentum_4, m_memory + i);
        // printf("Debug: float32x4_t momentum_4[8] = %p\n", momentum_4);

        float32x4_t variance_4[8];
        simd_load(variance_4, v_memory + i);
        // printf("Debug: float32x4_t variance_4[8] = %p\n", variance_4);

        float32x4_t param_4[8];
        simd_load(param_4, params_memory + i);
        // printf("Debug: float32x4_t param_4[8] = %p\n", param_4);

        // if(i == 0){
        //     for (int j = 0; j < 8; j++) {
        //         float param = ((float*)&param_4[0])[j];
        //         float grad = ((float*)&grad_4[0])[j];
        //         float momentum = ((float*)&momentum_4[0])[j];
        //         float variance = ((float*)&variance_4[0])[j];
        //         printf("(current)Before => param: %f, grad: %f, momentum: %f, variance: %f\n", param, grad, momentum, variance);
        //     }
        // }

        // gradient scaling
        simd_mul(grad_4, grad_4, grad_scale_4);

        // update momentum and variance
        simd_mul(momentum_4, momentum_4, betta1_4);
        simd_fma(momentum_4, grad_4, betta1_minus1_4, momentum_4);
        simd_mul(variance_4, variance_4, betta2_4);
        simd_mul_ptr(grad_4, grad_4, grad_4);
        simd_fma(variance_4, grad_4, betta2_minus1_4, variance_4);
        simd_sqrt(grad_4, variance_4);
        simd_fma_scalar(grad_4, grad_4, bias2_sqrt, eps_4);
        simd_div(grad_4, momentum_4, grad_4);
        
        // weight_decay
        if (weight_decay > 0) {
            simd_fma(param_4, param_4, weight_decay_4, param_4);
        }
        
        // update parameters
        simd_fma(param_4, grad_4, step_size_4, param_4);

        // store the updated values
        simd_store(params_memory + i, param_4);
        simd_store(m_memory + i, momentum_4);
        simd_store(v_memory + i, variance_4);
        
        // bf16 conversion
        // bf16_simd_store(grads_memory + i, param_4);
        // bf16_simd_store_with_rounding(grads_memory + i, param_4);
        simd_stochastic_rounding(param_4, grads_memory + i, seed_4);




        // if(i==0){
        //     // printf("params_memory[0] = %f\n", params_memory[0]);
        //     // printf("grads_memory[0] = %f\n", (float)grads_memory[0]);    
        //     float grad = ((float*)&grad_4[0])[0];
        //     printf("grad: %f\n", grad);
        // }

        // if(i == 0){
        //     // for (int j = 0; j < 8; j++) {
        //     //     float param = params_memory[j];
        //     //     float grad = ((float*)&grad_4[0])[j];
        //     //     float momentum = ((float*)&momentum_4[0])[j];
        //     //     float variance = ((float*)&variance_4[0])[j];
        //     //     printf("(current)After => param: %f, grad: %f, momentum: %f, variance: %f\n", param, grad, momentum, variance);
        //     // }
        //     for (int j = 0; j < 8; j++) {
        //         float param = ((float*)&param_4[0])[j];
        //         float grad = ((float*)&grad_4[0])[j];
        //         float momentum = ((float*)&momentum_4[0])[j];
        //         float variance = ((float*)&variance_4[0])[j];
        //         printf("(current)After => param: %f, grad: %f, momentum: %f, variance: %f\n", param, grad, momentum, variance);
        //     }
        // }
    }
}


void gpt2_update_cpu_stcX_grscX(float *params_memory, uint16_t *grads_memory, float *m_memory, float *v_memory, size_t num_parameters, float learning_rate, float beta1, float beta2, float eps, float weight_decay, int t) {
    // printf("Debug: gpt2_update_cpu\n");
    
    // set up variables for bias correction
    float beta1_t = powf(beta1, t);
    float beta2_t = powf(beta2, t);
    float bias_correction1 = 1.0f - beta1_t;
    float bias_correction2 = 1 / sqrtf(1.0f - beta2_t);

    // set up NEON variables
    float32x4_t betta1_4 = SIMD_SET(beta1);
    float32x4_t betta2_4 = SIMD_SET(beta2);
    float32x4_t betta1_minus1_4 = SIMD_SET(1.0f - beta1);
    float32x4_t betta2_minus1_4 = SIMD_SET(1.0f - beta2);
    float32x4_t bias2_sqrt = SIMD_SET(bias_correction2);
    float32x4_t eps_4 = SIMD_SET(eps);
    float step_size = -learning_rate / bias_correction1;
    float32x4_t step_size_4 = SIMD_SET(step_size);
    
    float w_decay = -1 * learning_rate * weight_decay;
    float32x4_t weight_decay_4 = SIMD_SET(w_decay);

    // float32x4_t grad_scale_4 = SIMD_SET(grad_scale);
    // float32x4_t seed_4 = SIMD_SET(seed);

    // printf("Debug: float *params_memory = %p\n", params_memory);
    // printf("Debug: float *grads_memory = %p\n", grads_memory);
    // printf("Debug: float *m_memory = %p\n", m_memory);
    // printf("Debug: float *v_memory = %p\n", v_memory);
    // printf("Debug: size_t num_parameters = %lu\n", num_parameters);

    // printf("params[0] = %f\n", params_memory[0]);
    // process in parallel using OpenMP
#pragma omp parallel for
    for (size_t i = 0; i < num_parameters; i += SIMD_WIDTH * 8) {
        // printf("Debug: i = %lu\n", i);
        // load gradient, momentum, variance, and parameter values via SIMD

        float32x4_t grad_4[8];
        // simd_load(grad_4, grads_memory + i);
        bf16_simd_load(grad_4, grads_memory + i);
        // printf("Debug: float32x4_t grad_4[8] = %p\n", grad_4);

        // debug grad -----------------------------------
        // if (i == 0) {
        //     // check and print each element of grad_4[0]
        //     float grad_values[32];
        //     simd_store(grad_values, grad_4); // store the vector into a regular array

        //     // print each element
        //     printf("grad_4[0]: %f, %f, %f, %f\n", grad_values[0], grad_values[1], grad_values[2], grad_values[3]);
        // }
        // debug end -----------------------------------

        float32x4_t momentum_4[8];
        simd_load(momentum_4, m_memory + i);
        // printf("Debug: float32x4_t momentum_4[8] = %p\n", momentum_4);

        float32x4_t variance_4[8];
        simd_load(variance_4, v_memory + i);
        // printf("Debug: float32x4_t variance_4[8] = %p\n", variance_4);

        float32x4_t param_4[8];
        simd_load(param_4, params_memory + i);
        // printf("Debug: float32x4_t param_4[8] = %p\n", param_4);

        // if(i == 0){
        //     for (int j = 0; j < 8; j++) {
        //         float param = ((float*)&param_4[0])[j];
        //         float grad = ((float*)&grad_4[0])[j];
        //         float momentum = ((float*)&momentum_4[0])[j];
        //         float variance = ((float*)&variance_4[0])[j];
        //         printf("(current)Before => param: %f, grad: %f, momentum: %f, variance: %f\n", param, grad, momentum, variance);
        //     }
        // }

        // gradient scaling
        // simd_mul(grad_4, grad_4, grad_scale_4);

        // update momentum and variance
        simd_mul(momentum_4, momentum_4, betta1_4);
        simd_fma(momentum_4, grad_4, betta1_minus1_4, momentum_4);
        simd_mul(variance_4, variance_4, betta2_4);
        simd_mul_ptr(grad_4, grad_4, grad_4);
        simd_fma(variance_4, grad_4, betta2_minus1_4, variance_4);
        simd_sqrt(grad_4, variance_4);
        simd_fma_scalar(grad_4, grad_4, bias2_sqrt, eps_4);
        simd_div(grad_4, momentum_4, grad_4);
        
        // weight_decay
        if (weight_decay > 0) {
            simd_fma(param_4, param_4, weight_decay_4, param_4);
        }
        
        // update parameters
        simd_fma(param_4, grad_4, step_size_4, param_4);

        // store the updated values
        simd_store(params_memory + i, param_4);
        simd_store(m_memory + i, momentum_4);
        simd_store(v_memory + i, variance_4);
        
        // bf16 conversion
        // bf16_simd_store(grads_memory + i, param_4);
        bf16_simd_store_with_rounding(grads_memory + i, param_4);
        // simd_stochastic_rounding(param_4, grads_memory + i, seed_4);




        // if(i==0){
        //     // printf("params_memory[0] = %f\n", params_memory[0]);
        //     // printf("grads_memory[0] = %f\n", (float)grads_memory[0]);    
        //     float grad = ((float*)&grad_4[0])[0];
        //     printf("grad: %f\n", grad);
        // }

        // if(i == 0){
        //     // for (int j = 0; j < 8; j++) {
        //     //     float param = params_memory[j];
        //     //     float grad = ((float*)&grad_4[0])[j];
        //     //     float momentum = ((float*)&momentum_4[0])[j];
        //     //     float variance = ((float*)&variance_4[0])[j];
        //     //     printf("(current)After => param: %f, grad: %f, momentum: %f, variance: %f\n", param, grad, momentum, variance);
        //     // }
        //     for (int j = 0; j < 8; j++) {
        //         float param = ((float*)&param_4[0])[j];
        //         float grad = ((float*)&grad_4[0])[j];
        //         float momentum = ((float*)&momentum_4[0])[j];
        //         float variance = ((float*)&variance_4[0])[j];
        //         printf("(current)After => param: %f, grad: %f, momentum: %f, variance: %f\n", param, grad, momentum, variance);
        //     }
        // }
    }
}