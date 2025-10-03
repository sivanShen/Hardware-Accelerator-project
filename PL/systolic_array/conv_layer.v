`timescale 1ns / 1ps

module conv_layer #(parameter depth=3, bit_width=8, acc_width=8, output_size=3)( // depth is kernel size
    input clk_bram,
    input control,
    input reset,
    input [(bit_width*depth)-1:0] data_arr,
    output reg [7:0] acc_out
    );
    wire [7:0] data_out00, data_out01, data_out02, data_out10, data_out11, data_out12, data_out20, data_out21, data_out22;
    wire [7:0] wt_out00, wt_out01, wt_out02, wt_out10, wt_out11, wt_out12, wt_out20, wt_out21, wt_out22;
    wire [7:0] acc_out00, acc_out01, acc_out02, acc_out10, acc_out11, acc_out12, acc_out20, acc_out21, acc_out22;//[7:0] for simple
    wire [(bit_width*depth)-1:0] wt_arr;
    wire [7:0] bram_out;
    wire D3,CLR;
    wire clk_PE;
    
    reg [acc_width-1:0] outFM [output_size*output_size-1:0];
    reg [3:0] conv_cnt = 0; //count from 5 to (5+size) , cnt_outFM1 and cnt_outFM2 is for output feature map
    reg [3:0] FM_addr = 0; //count from 0 to size^2-1
    reg fst_conv_row_flag = 0;
    
    //read weight from BRAM
    read_bram_mem weight(clk_bram,reset, wt_arr);
    
    //write output feature map to BRAM
    write_bram_mem outputFM(clk_PE,reset,control,fst_conv_row_flag,conv_cnt,FM_addr,acc_out22, acc_out12, acc_out02);
    
    //Clock divided by 3
    clk_divided_by_3 clk_pe(clk_bram,clk_PE,reset);
    
    PE pe00 (clk_PE, control, reset, conv_cnt, 32'b0, data_arr[7:0],  wt_arr[23:16], acc_out00, data_out00, wt_out00);
    PE pe10 (clk_PE, control, reset, conv_cnt, 32'b0, data_out00,  wt_arr[15:8], acc_out10, data_out10, wt_out10);
    PE pe20 (clk_PE, control, reset, conv_cnt, 32'b0, data_out10,  wt_arr[7:0], acc_out20, data_out20, wt_out20);
    
    PE pe01 (clk_PE, control, reset, conv_cnt, acc_out00, data_arr[15:8], wt_out00, acc_out01, data_out01, wt_out01);
    PE pe11 (clk_PE, control, reset, conv_cnt, acc_out10, data_out01, wt_out10, acc_out11, data_out11, wt_out11);
    PE pe21 (clk_PE, control, reset, conv_cnt, acc_out20, data_out11, wt_out20, acc_out21, data_out21, wt_out21);
    
    PE pe02 (clk_PE, control, reset, conv_cnt, acc_out01, data_arr[23:16], wt_out01, acc_out02, data_out02, wt_out02);
    PE pe12 (clk_PE, control, reset, conv_cnt, acc_out11, data_out02, wt_out11, acc_out12, data_out12, wt_out12);
    PE pe22 (clk_PE, control, reset, conv_cnt, acc_out21, data_out12, wt_out21, acc_out22, data_out22, wt_out22);
    
    always @(posedge clk_PE) begin
          acc_out <= acc_out22 + acc_out12 + acc_out02;
          if(control == 1) conv_cnt <= 0;
          else begin
              if(fst_conv_row_flag && (conv_cnt == 4'd4)) begin
                conv_cnt <= 0;
              end
              else if(conv_cnt == 4'd8) begin
                conv_cnt <= 0;
                fst_conv_row_flag <= 1;
              end
              else conv_cnt <= conv_cnt + 1;
              
              if(~fst_conv_row_flag && (conv_cnt >= 4'd5 && conv_cnt <= 4'd7)) begin
                outFM[FM_addr] <= acc_out22 + acc_out12 + acc_out02;
                if(FM_addr == 4'd8) FM_addr <= 0;
                else FM_addr <= FM_addr + 1;
              end
              else if(fst_conv_row_flag && (conv_cnt >= 4'd1 && conv_cnt <= 4'd3)) begin
                outFM[FM_addr] <= acc_out22 + acc_out12 + acc_out02;
                if(FM_addr == 4'd8) FM_addr <= 0;
                else FM_addr <= FM_addr + 1;
              end
          end
    end
endmodule 