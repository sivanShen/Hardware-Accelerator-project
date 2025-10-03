`timescale 1ns / 1ps
module BRAMX(clk, reset, rise_out_valid_1, fall_out_valid_1, fall_input_valid_2, out_data_1, doutx
    );
    input clk;
    input reset;
    input rise_out_valid_1;
    input fall_out_valid_1;
    input fall_input_valid_2; 
    input [63:0] out_data_1;
    output [31:0] doutx;
    
    reg [9:0] cnt_BRAMX;
    reg [31:0] out_data_temp;
    
    // ---------------------------------------------------------------- BRAM X signal ---------------------------------------------------------------- 
    wire        clkx; 
    reg          enx;             
    reg          wex;             
    reg          [6:0]   addrx;            
    wire        [31:0] dinx;               
    // --- BRAMX ---
    blk_mem_gen_3 bram_X(clkx, enx, wex, addrx, dinx, doutx);
    
    assign clkx = ~clk;
    assign dinx = out_data_temp;
    // ---------------------------------------------------------------- cnt control ---------------------------------------------------------------- 
    always @(posedge clk) begin
        if(~reset || fall_input_valid_2 == 1) cnt_BRAMX <= 0;
        else if(rise_out_valid_1) cnt_BRAMX <= 1;
        else if(cnt_BRAMX >= 1) cnt_BRAMX <= cnt_BRAMX + 1;
        else cnt_BRAMX <= cnt_BRAMX;
    end
    // ---------------------------------------------------------------- out_data_temp ---------------------------------------------------------------- 
    always @(negedge clk) begin
        if(~reset) out_data_temp <= 0;
        else if(rise_out_valid_1 || (cnt_BRAMX >= 1 && cnt_BRAMX <= 127)) begin
            if(cnt_BRAMX[0] == 0) out_data_temp <= out_data_1[63:32];
            else if(cnt_BRAMX[0] == 1) out_data_temp <= out_data_1[31:0];
        end
        else out_data_temp <= out_data_temp;
    end
    // ---------------------------------------------------------------- addrx control ----------------------------------------------------------------     
    always @(posedge clk) begin
        if(~reset) addrx <= 0;
        else if(cnt_BRAMX >= 1 && cnt_BRAMX <= 127) begin
            if(cnt_BRAMX[0] == 1) addrx <= addrx + 1;
            else if(cnt_BRAMX[0] == 0) begin
                if(addrx >= 112 && addrx <= 127) addrx <= addrx - 7'd111;
                else addrx <= addrx + 15;
            end
        end
        else if(cnt_BRAMX >= 128 && cnt_BRAMX <= 256) begin
            if(cnt_BRAMX == 128 || cnt_BRAMX == 129) addrx <= 0;
            else addrx <= addrx + 1;
        end 
        else addrx <= addrx;
    end
    // ---------------------------------------------------------------- enx control ----------------------------------------------------------------         
    always @(negedge clk) begin
        if(~reset || fall_input_valid_2) enx <= 0;
        else enx <= 1;
    end
    // ---------------------------------------------------------------- wex control ----------------------------------------------------------------         
    always @(negedge clk) begin
        if(~reset || fall_input_valid_2) wex <= 1;
        else if(fall_out_valid_1) wex <= 0;
        else wex <= wex;
    end
    
endmodule
