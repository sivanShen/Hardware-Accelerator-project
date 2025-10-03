`timescale 1ns / 1ps

module FFT2(clk, reset, doutx, fall_out_valid_1, fall_input_valid_2);
    input    clk;
    input    reset;
    input    [31:0] doutx;
    input    fall_out_valid_1;
    output fall_input_valid_2;
        
    // ---------------------------------------------------------------- BRAM B signal (send result to PS)---------------------------------------------------------------- 
    wire        clkb1,clkb2;            
    reg         enb1,enb2;             
    wire        web1,web2;             
    reg          [6:0]   addrb1,addrb2;            
    wire        [31:0] dinb1,dinb2;              
    wire        [31:0] doutb1,doutb2;                   
    // --- BRAM B ---
    blk_mem_gen_1 dual_port_bram_B(
        clkb1, enb1, web1, addrb1, dinb1, doutb1,
        clkb2, enb2, web2, addrb2, dinb2, doutb2
    );
    
    // ---------------------------------------------------------------- FFT2 signal ---------------------------------------------------------------- 
    wire clk_fft;     // 1/2 frequency of clk             
    reg   rst_fft;     // active low    
    // --- config signal shared by two FFT IP ---
    reg   config_valid;  
    wire config_data;
    //---------------------------- 
    reg   input_valid_2;
    wire  data_ready = 1; 
    reg   [63:0] input_data_temp_2; 
    //---------------------------- 
    wire input_ready = 1;   
    wire out_valid_2;   
    wire [63:0] out_data_2;
    //---------------------------- 
    wire event_frame_started_2;     
    wire event_tlast_unexpected_2;
    wire event_tlast_missing_2;
    wire event_data_in_channel_halt_2;
    reg   input_last_2;    
    wire out_last_2;
    
    reg   [9:0] cnt_FFT2;
    reg   [9:0] cnt_rst;
    reg   [3:0] cnt_config;
    reg   [63:0] input_data_temp_2;
    reg   [31:0] out_data_temp_2;
    reg   input_valid_reg;
    reg   out_valid_reg;
    wire  fall_out_valid_2;
    wire  rise_out_valid_2;
    reg   [2:0] cnt_ClkDivider;

// ---------------------------------------------------------------- cnt_FFT2 control ----------------------------------------------------------------
    always @(posedge clk) begin
        if(~reset || fall_out_valid_2 == 1) cnt_FFT2 <= 0;
        else if(fall_out_valid_1 == 1) cnt_FFT2 <= 1;
        else if(cnt_FFT2 >= 1) cnt_FFT2 <= cnt_FFT2 + 1;
        else cnt_FFT2 <= cnt_FFT2;
    end
    
// ---------------------------------------------------------------- input_data_temp_2 ----------------------------------------------------------------
    always @(posedge ~clk) begin
        if(~reset) input_data_temp_2 <= 0;
        else if(cnt_FFT2 >= 4 && cnt_FFT2 <= 131) begin
            if(cnt_FFT2[0] == 0) input_data_temp_2[63:32] <= doutx;
            else if(cnt_FFT2[0] == 1) input_data_temp_2[31:0] <= doutx;
        end
    end
    
    assign clkb1 = ~clk;
    assign web1 = 1;
    assign dinb1 = out_data_temp_2;
    
// ---------------------------------------------------------------- BRAM B enb1 control ----------------------------------------------------------------
    always @(posedge ~clk) begin
        if(~reset) enb1 <= 0;
        else if(cnt_FFT2 >= 174 && cnt_FFT2 < 302) enb1 <= 1;
        else enb1 <= 0;
    end
// ---------------------------------------------------------------- BRAM B addr control ----------------------------------------------------------------
    always @(posedge clk) begin
        if(~reset) addrb1 <= 0;
        else if(cnt_FFT2 >= 175 && cnt_FFT2 <= 302)  begin
            if(addrb1[0] == 0) addrb1 <= addrb1 + 1;
            else if(addrb1[0] == 1) begin
                if(addrb1 >= 112 && addrb1 <= 127) addrb1 <= addrb1 - 7'd111;
                else addrb1 <= addrb1 + 15;
            end
        end
        else addrb1 <= 0;
    end
    // ---------------------------------------------------------------- out_data_temp_2 ----------------------------------------------------------------
    always @(posedge ~clk) begin
        if(~reset) out_data_temp_2 <= 0;
        else if(cnt_FFT2 >= 174 && cnt_FFT2 <= 301) begin
            if(cnt_FFT2[0] == 0) out_data_temp_2 <= out_data_2[63:32];
            else if(cnt_FFT2[0] == 1) out_data_temp_2 <= out_data_2[31:0];
        end
        else out_data_temp_2 <= 0;  
    end
    
// ---------------------------------------------------------------- FFT2 input_valid control ----------------------------------------------------------------    
    always @(posedge clk) begin
        if(~reset) input_valid_2 <= 0;
        else if(cnt_FFT2 >= 4 && cnt_FFT2 <= 131) input_valid_2 <= 1;
        else input_valid_2 <= 0;
    end

// ---------------------------------------------------------------- FFT config_valid control ----------------------------------------------------------------
    always @(posedge clk) begin
        if(~reset) begin
            config_valid <= 0;
            cnt_config <= 0;
        end
        else if(cnt_config == 10) begin
            config_valid <= 0;
            cnt_config <= cnt_config;
        end
        else if(config_ready == 1) begin
            cnt_config <= cnt_config + 1;
            config_valid <= 1;
        end
        else config_valid <= 0;
    end
    
    // ---------------------------------------------------------------- reset for FFT ----------------------------------------------------------------
    always @(posedge clk) begin
        if(~reset) cnt_rst <= 0;
        else cnt_rst <= cnt_rst + 1;
    end
    
    always @(posedge clk) begin
        if(~reset) rst_fft <= 0;
        else if(cnt_rst <= 5) rst_fft <= 0;
        else rst_fft <= 1;
    end
    
    // ---------------------------------------------------------------- clk_divider (for clk_fft) ----------------------------------------------------------------
    always @(posedge clk) begin
        if(~reset)  cnt_ClkDivider <= 0;
        else cnt_ClkDivider <= cnt_ClkDivider + 1;
    end
    assign clk_fft = cnt_ClkDivider[0]; // clk_fft = clk/2
    
    // ---------------------------------------------------------------- fall_input_valid_2 ----------------------------------------------------------------
    assign fall_input_valid_2 = ~input_valid_2 &&  input_valid_reg;
    assign fall_out_valid_2 = ~out_valid_2 &&  out_valid_reg;
    assign rise_out_valid_2 = out_valid_2 &&  ~out_valid_reg;
    always @(posedge clk) begin
        if(~reset) begin
            input_valid_reg <= 0;
            out_valid_reg <= 0;
        end 
        else begin
            input_valid_reg <= input_valid_2;
            out_valid_reg <= out_valid_2;
        end
    end
    
    xfft_0 FFT1 (
        .aclk(clk_fft),
        .aresetn(rst_fft),
        .s_axis_config_tdata(config_data),
        .s_axis_config_tvalid(config_valid),
        .s_axis_config_tready(config_ready),
        .s_axis_data_tdata(input_data_temp_2),
        .s_axis_data_tvalid(input_valid_2),
        .s_axis_data_tready(data_ready),
        .s_axis_data_tlast(input_last_2),
        .m_axis_data_tdata(out_data_2),
        .m_axis_data_tvalid(out_valid_2),
        .m_axis_data_tlast(out_last_2),
        .m_axis_data_tready(input_ready),
        .event_frame_started(event_frame_started_2),
        .event_tlast_unexpected(event_tlast_unexpected_2),
        .event_tlast_missing(event_tlast_missing_2),
        .event_data_in_channel_halt(event_data_in_channel_halt_2)
    );
endmodule
