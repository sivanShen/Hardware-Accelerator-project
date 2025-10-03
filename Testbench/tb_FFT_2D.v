`timescale 1ns / 1ps
module tb_FFT_2D(
    );
    reg clk;
    reg reset;
    reg start;
    reg [1:0] state;
    wire config_ready;
    wire flag_cnt_0;
    
    FFT_2D fft_2D(clk, reset, start, state, config_ready, flag_cnt_0);
    
    always #1 clk = ~clk;
    
    initial begin
        clk <= 0;
        reset <= 0;
        start <= 0;
        state <= 0;
        #10
        reset <= 1;
        #10
        wait (config_ready == 1);
        start <= 1;
        #10
        start <= 0;
    end
endmodule
