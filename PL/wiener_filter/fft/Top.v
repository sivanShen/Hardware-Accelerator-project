`timescale 1ns / 1ps
module FFT_2D(clk, reset, start, state, config_ready, flag_cnt_0
    );
    input clk;
    input reset;
    input start;
    input [1:0] state;
    output config_ready;
    output flag_cnt_0;
    
    wire fall_input_valid_1;
    wire rise_out_valid_1;
    wire fall_out_valid_1;
    wire [63:0] out_data_1;
    wire [31:0] doutx;
    wire fall_input_valid_2;
    
    FFT1 fft1(clk, reset, start, state, fall_input_valid_1, rise_out_valid_1, fall_out_valid_1, config_ready,
               flag_cnt_0, out_data_1);
    BRAMX bramx(clk, reset, rise_out_valid_1, fall_out_valid_1, fall_input_valid_2, out_data_1, doutx);
    FFT2 fft2(clk, reset, doutx, fall_out_valid_1, fall_input_valid_2);
endmodule
