`timescale 1ns / 1ps

// sample testbench for a 3X3 Systolic Array

module tb_conv;

	// Inputs
	reg clk;
	reg reset;
	reg control;
	reg [23:0] data_arr;

	// Outputs
	wire [7:0] acc_out;

	conv_layer conv (
		.clk_bram(clk), 
		.control(control),
		.reset(reset),
		.data_arr(data_arr), 
		.acc_out(acc_out)
	);

	initial begin
		// Initialize Inputs
		clk = 0;
		control = 0;
		reset = 1;
		data_arr = 0;
		
		#5;
		reset = 0;
       end

		always
		#1 clk=!clk;
		
		initial begin
		#7.5
		control=1;
		
		#18
		control=0;
		data_arr=24'h 000001;
		
		#6
		data_arr=24'h 000302;
		
		#6
		data_arr=24'h 030201;
		
		#6
		data_arr=24'h 010203;
		
		#6
		data_arr=24'h 010101;
		
		#6
		data_arr=24'h 020203;
		
		#6
		data_arr=24'h 010302;
		
		#6
		data_arr=24'h 030102;
		
		#6
		data_arr=24'h 020101;
		
		#6
		data_arr=24'h 010202;
		
		#6
		data_arr=24'h 020103;
		
		#6
		data_arr=24'h 040301;
		
		#6
		data_arr = 24'h 010201;
		
		#6
		data_arr = 24'h 010102;
		
		#6
		data_arr = 24'h 010201;
		
		#6
		data_arr = 24'h 010400;
		
		#6
		data_arr = 24'h 030000;
		
		end
      
endmodule
