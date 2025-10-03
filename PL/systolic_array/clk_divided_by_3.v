`timescale 1ns / 1ps

module clk_divided_by_3(clk_bram,clk_PE,reset);
    input clk_bram;
    input reset;
    output clk_PE;
    
    wire D3,CLR;
    reg D1=0,D2=1,Q1,Q2,Q3;
    reg [1:0] Wait = 2'd0; //wait 2 clk_bram
    
    //Clock divided by 3
    always @(posedge clk_bram) begin
        if(reset) begin
            D1 <= 0;
            Q1 <= 0;
        end
        else if(Wait != 2'd2) Wait <= Wait + 1;
        else if((~Q1 & Q2) == 1) begin
            D1 <= 1;
            D2 <= 1;
            Q1 <= 0;
            Q2 <= 0;
        end
        else begin
            D1 <= ~D1;
            Q1 <= D1;
        end
    end
    
    always @(negedge Q1) begin
        if(reset) begin
            D2 <= 1;
            Q2 <= 0;
        end
        else begin
            D2 <= ~D2;
            Q2 <= D2;
        end
    end
    
    assign D3 = Q2;
    
    always @(negedge clk_bram) begin
        if(reset) begin
            Q3 <= 0;
        end
        else Q3 <= D3;
    end
    
    assign clk_PE = Q3 | Q2;
endmodule
