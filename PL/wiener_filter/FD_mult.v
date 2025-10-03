`timescale 1ns / 1ps

// Wiener 濾波器模組，用於頻域處理（複數運算），計算去模糊後的 FFT 結果
module wiener(clk, reset, img_real, img_imag, psf_real, psf_imag, Wiener_filter_real, Wiener_filter_imag, result_fft_real, result_fft_imag);

    input clk;                     // 時脈輸入
    input reset;                   // 號

    input signed [31:0] img_real; // 輸入影像 FFT 實部
    input signed [31:0] img_imag; // 輸入影像 FFT 虛部
    input signed [31:0] psf_real; // PSF（點擴散函數）FFT 實部
    input signed [31:0] psf_imag; // PSF FFT 虛部

    output signed [31:0] Wiener_filter_real; // Wiener 濾波器實部輸出
    output signed [31:0] Wiener_filter_imag; // Wiener 濾波器虛部輸出
    output reg signed [31:0] result_fft_real; // 經濾波後的 FFT 實部
    output reg signed [31:0] result_fft_imag; // 經濾波後的 FFT 虛部
    
    // 暫存與中間變數
    reg signed [31:0] psf_conj_real_temp1, psf_conj_imag_temp1;
    reg [31:0] psf_abs2; // |PSF|^2 = 實部平方 + 虛部平方
    reg signed [31:0] psf_conj_real_temp1_shift16, psf_conj_imag_temp1_shift16;
    reg signed [31:0] psf_conj_real_temp2, psf_conj_imag_temp2;
    reg [31:0] add_result; // |PSF|^2 + noise
    reg signed [31:0] tempa, tempb;
    reg [31:0] tempc;
    reg [63:0] temp_a, temp_b, temp_c;
    reg [31:0] wiener_filter_real, wiener_filter_imag;

    // 影像資料 pipeline 暫存
    reg [31:0] img_real_temp1, img_imag_temp1, img_real_temp2, img_imag_temp2, img_real_temp3, img_imag_temp3;

    // 濾波後複數乘積的中間結果
    reg signed [31:0] result_real_1, result_real_2, result_imag_1, result_imag_2;

    integer noise = 655; // 模擬雜訊強度值
    integer i, j;

    // 依照正負號決定 Wiener filter 輸出的符號
    assign Wiener_filter_real = (psf_conj_real_temp2[31]) ? wiener_filter_real * -1 : wiener_filter_real;
    assign Wiener_filter_imag = (psf_conj_imag_temp2[31]) ? wiener_filter_imag * -1 : wiener_filter_imag;

    // 第一階段：計算 PSF 的共軛與模長平方
    always @(posedge clk) begin
        if(reset) begin
            psf_abs2 <= 0;
            psf_conj_real_temp1 <= 0;
            psf_conj_imag_temp1 <= 0;
            img_real_temp1 <= 0;
            img_imag_temp1 <= 0;
        end else begin
            psf_abs2 <= (psf_real * psf_real) + (psf_imag * psf_imag); // |PSF|^2
            psf_conj_real_temp1 <= psf_real;       // PSF 共軛實部
            psf_conj_imag_temp1 <= psf_imag * -1;  // PSF 共軛虛部
            img_real_temp1 <= img_real;            // 傳遞 img 到下一級
            img_imag_temp1 <= img_imag;
        end
    end

    // 第二階段：加雜訊並左移 16 bits
    always @(posedge clk) begin
        if(reset) begin
            add_result <= 0;
            psf_conj_real_temp1_shift16 <= 0;
            psf_conj_imag_temp1_shift16 <= 0;
            img_real_temp2 <= 0;
            img_imag_temp2 <= 0;
        end else begin
            add_result <= noise + psf_abs2;                        // |PSF|^2 + noise
            psf_conj_real_temp1_shift16 <= psf_conj_real_temp1 <<< 16; // 左移提高精度
            psf_conj_imag_temp1_shift16 <= psf_conj_imag_temp1 <<< 16;
            img_real_temp2 <= img_real_temp1;
            img_imag_temp2 <= img_imag_temp1;
        end
    end

    // 第三階段：做除法前的符號處理與傳遞
    always @(posedge clk) begin
        if(reset) begin
            tempa <= 0; tempb <= 0; tempc <= 0;
            img_real_temp3 <= 0;
            img_imag_temp3 <= 0;
        end else begin
            // 確保除法用的是正數
            tempa <= (psf_conj_real_temp1_shift16[31]) ? -psf_conj_real_temp1_shift16 : psf_conj_real_temp1_shift16;
            tempb <= (psf_conj_imag_temp1_shift16[31]) ? -psf_conj_imag_temp1_shift16 : psf_conj_imag_temp1_shift16;
            tempc <= add_result;
            psf_conj_real_temp2 <= psf_conj_real_temp1_shift16;
            psf_conj_imag_temp2 <= psf_conj_imag_temp1_shift16;
            img_real_temp3 <= img_real_temp2;
            img_imag_temp3 <= img_imag_temp2;
        end
    end

    // 第四階段：實作定點除法演算法
    always @(tempa or tempb) begin
        if(reset) begin
            temp_a = 0;
            temp_b = 0;
            temp_c = 0;
        end else begin
            temp_a = {32'b0, tempa}; // 擴展成 64-bit
            temp_b = {32'b0, tempb};
            temp_c = {tempc, 32'b0}; // 被除數左移

            // 使用移位減法的除法器（手動實作）
            for(i = 0; i < 32; i = i + 1) begin
                temp_a = {temp_a[62:0], 1'b0};  
                temp_b = {temp_b[62:0], 1'b0};
                if(temp_a[63:32] >= tempc)
                    temp_a = temp_a - temp_c + 1'b1;
                if(temp_b[63:32] >= tempc)
                    temp_b = temp_b - temp_c + 1'b1;
            end

            // 最後結果右移 5 bits 做縮放
            wiener_filter_real = temp_a[31:0] >>> 5;
            wiener_filter_imag = temp_b[31:0] >>> 5;
        end
    end

    // 第五階段：濾波器與影像頻譜進行複數乘法
    always @(posedge clk) begin
        if(reset) begin
            result_real_1 <= 0;
            result_real_2 <= 0;
            result_imag_1 <= 0;
            result_imag_2 <= 0;
        end else begin
            result_real_1 <= Wiener_filter_real * img_real_temp3;
            result_real_2 <= Wiener_filter_imag * img_imag_temp3;
            result_imag_1 <= Wiener_filter_real * img_imag_temp3;
            result_imag_2 <= Wiener_filter_imag * img_real_temp3;
        end
    end

    // 第六階段：組合出最終的 FFT 輸出
    always @(posedge clk) begin
        if(reset) begin
            result_fft_real <= 0;
            result_fft_imag <= 0;
        end else begin
            result_fft_real <= (result_real_1 - result_real_2) >>> 3; // 複數實部
            result_fft_imag <= (result_imag_1 + result_imag_2) >>> 3; // 複數虛部
        end
    end

endmodule
