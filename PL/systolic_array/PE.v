module PE #(
    parameter bit_width = 8,
    parameter acc_width = 8//for simple
)(
    input clk,
    input control,
    input reset,
    input [3:0] cnt_outFM1,
    input [acc_width - 1:0] acc_in,
    input [bit_width - 1:0] data_in,
    input [bit_width - 1:0] wt_path_in,
    output reg [acc_width - 1:0] acc_out,
    output reg [bit_width - 1:0] data_out,
    output reg [bit_width - 1:0] wt_path_out
);

    reg [bit_width + bit_width - 1:0] result;
    reg [acc_width - 1:0] acc_reg;
    reg [bit_width - 1:0] weight_reg;
    

    always @(posedge clk) begin 
        if(control)begin
            wt_path_out <= wt_path_in;
            weight_reg <= wt_path_in;
        end
        else begin
            data_out <= data_in;
            acc_out <= acc_reg;
        end
    end

    always @(*) begin
        result = data_in * weight_reg;
        acc_reg = acc_in + result;
    end
endmodule