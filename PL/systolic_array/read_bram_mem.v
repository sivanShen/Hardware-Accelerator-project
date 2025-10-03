`timescale 1ns / 1ps

module read_bram_mem(clk_bram,reset,wt_arr
    );
    input clk_bram;
    input reset;
    output reg [23:0] wt_arr;
    
    reg [1:0] Wait;
    reg [1:0] cnt = 2'd0;
    reg [3:0] addr_cnt = 4'd0;
    wire ena = 1;
    wire [7:0] bram_out;
    wire wea=0;
    wire [7:0] dina = 8'd0;
    
    blk_mem_gen_0 bram_weight (.clka(clk_bram), .ena(ena), .wea(wea), .addra(addr_cnt), .dina(dina), .douta(bram_out));

    always @(posedge clk_bram) begin
        if(reset) addr_cnt <= 0;
        else addr_cnt <= addr_cnt + 1;
    end
    
    always @(posedge clk_bram) begin
        if(reset) begin
            Wait <= 0;
            cnt <= 0;
        end
        else if(Wait != 2) Wait <= Wait + 1;
        else begin
                case(cnt)
                    2'd0 : wt_arr[7:0] <= bram_out;
                    2'd1 : wt_arr[15:8] <= bram_out;
                    2'd2 : wt_arr[23:16] <= bram_out;
                endcase
                if(cnt == 2'd2) cnt <= 0;
                else cnt <= cnt + 1;
            end
        end
endmodule
    
