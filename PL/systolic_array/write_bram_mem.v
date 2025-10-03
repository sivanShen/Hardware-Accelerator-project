`timescale 1ns / 1ps

module write_bram_mem(clk_PE,reset,control,fst_conv_row_flag,conv_cnt,FM_addr,acc_out22, acc_out12, acc_out02
    );
    input clk_PE;
    input reset;
    input control;
    input fst_conv_row_flag;
    input [3:0] conv_cnt;
    input [3:0] FM_addr;
    input [7:0] acc_out22, acc_out12, acc_out02;
    
    wire ena;
    wire [7:0] bram_out;
    wire wea = 1;
    wire [7:0] dina;
    
    reg [7:0] outputFM[8:0];
    
    write_blk_mem bram_outputFM (.clka(clk_PE), .ena(ena), .wea(wea), .addra(FM_addr), .dina(dina), .douta(bram_out));

    assign dina = acc_out22 + acc_out12 + acc_out02;
    assign ena = ((~control) && ((~fst_conv_row_flag && (conv_cnt >= 4'd5 && conv_cnt <= 4'd7)) || 
                                                      (fst_conv_row_flag && (conv_cnt >= 4'd1 && conv_cnt <= 4'd3))))? 1:0;
    
    always @(posedge clk_PE) begin
          if(~control) begin
              if((~fst_conv_row_flag && (conv_cnt >= 4'd5 && conv_cnt <= 4'd7)) ||
                  (fst_conv_row_flag && (conv_cnt >= 4'd1 && conv_cnt <= 4'd3))) outputFM[FM_addr] <= bram_out;
          end
    end
    
endmodule
    
