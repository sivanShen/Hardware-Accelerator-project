`timescale 1ns / 1ps

module tb_wiener(
    );
    reg clk;
    reg reset;
    
    reg signed [31:0] img_real;
    reg signed [31:0] img_imag;
    reg signed [31:0] psf_real;
    reg signed [31:0] psf_imag;
    wire signed [31:0] Wiener_filter_real;
    wire signed [31:0] Wiener_filter_imag;
    wire signed [31:0] result_fft_real;
    wire signed [31:0] result_fft_imag;
    
    shortreal real_result_real;
    shortreal real_result_imag;
    
    wiener wiener_filter(clk, reset, img_real, img_imag, psf_real, psf_imag, Wiener_filter_real, Wiener_filter_imag,result_fft_real,result_fft_imag);
    
   always #5 clk = ~clk;
   
   initial begin
        clk = 0;
        reset = 1;
        img_real <= 0;
        img_imag <= 0;
        psf_real <= 0;
        psf_imag <= 0;
        
        #50;
        reset = 0;
    end
    //25952 8940
    initial begin
        #70
        img_real <= 32'd39843196;
        img_imag <= -32'd2036729;
        psf_real <= -32'd6;
        psf_imag <= -32'd23;
        #10
        img_real <= -32'd1965602;
        img_imag <= 32'd432177;
        psf_real <= 32'd91;
        psf_imag <= 32'd2;
        #10
        img_real <= -32'd1965602;
        img_imag <= 32'd432177;
        psf_real <= -32'd4;
        psf_imag <= -32'd159;
        #100;
        $finish;
    end
    
    always @(posedge clk) begin
    real_result_real = shortreal'(result_fft_real);
    real_result_imag = shortreal'(result_fft_imag);
    $display("Time=%0t | result_fft_real=%f, result_fft_imag=%f", $time, real_result_real, real_result_imag);
end
endmodule
