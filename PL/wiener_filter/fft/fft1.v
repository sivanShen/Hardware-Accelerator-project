`timescale 1ns / 1ps
module FFT1(clk,reset,start,state,fall_input_valid_1,rise_out_valid_1,fall_out_valid_1,config_ready,
                           flag_cnt_0,out_data_1);
    input    clk;
    input    reset;
    input    start;
    input    [1:0] state;
    output fall_input_valid_1;
    output rise_out_valid_1;
    output fall_out_valid_1;
    output config_ready;
    output flag_cnt_0;
    output [63:0] out_data_1;
    
    reg   [8:0] cnt_FFT1;
    reg   start_reg;
    wire start_rise;
    reg   [1:0] cnt_ClkDivider;
    reg   [9:0] cnt_rst;
    reg   [3:0] cnt_config;
    reg   input_valid_reg,out_valid_reg;
    
    // ---------------------------------------------------------------- BRAM A signal (input image to PL)---------------------------------------------------------------- 
    wire        clka1,clka2;            
    wire        ena1,ena2;             
    wire        wea1,wea2;             
    reg          [6:0]   addra1,addra2;            
    wire        [31:0] dina1,dina2;              
    wire        [31:0] douta1,douta2;                   
    // --- BRAMA ---
    blk_mem_gen_1 dual_port_bram_A(
        clka1, ena1, wea1, addra1, dina1, douta1,
        clka2, ena2, wea2, addra2, dina2, douta2
    );
    
    // ---------------------------------------------------------------- FFT signal ---------------------------------------------------------------- 
    wire clk_fft;     // 1/2 frequency of clk             
    reg   rst_fft;     // active low    
    // --- config signal shared by two FFT IP ---
    reg   config_valid;  
    wire config_data;
    //---------------------------- 
    reg   input_valid_1;
    wire  data_ready = 1; 
    reg   [63:0] input_data_temp_1; 
    //---------------------------- 
    wire input_ready = 1;   
    wire out_valid_1;   
    //---------------------------- 
    wire event_frame_started_1;     
    wire event_tlast_unexpected_1;
    wire event_tlast_missing_1;
    wire event_data_in_channel_halt_1;
    reg   input_last_1 ;    
    wire out_last_1 ;
    
    assign out_data = out_data_1;
    assign flag_cnt_0 = (cnt_FFT1 == 0);
    assign config_data = (state == 2'd0)? 8'b00000001 : 8'b0;
    
    // ---------------------------------------------------------------- cnt control ---------------------------------------------------------------- 
    always @(posedge clk) begin
        if(~reset || fall_out_valid_1) cnt_FFT1 <= 0;
        else if(start_rise) cnt_FFT1 <= 1;
        else if(cnt_FFT1 >= 1) cnt_FFT1 <= cnt_FFT1 + 1;
        else cnt_FFT1 <= cnt_FFT1;
    end
    // ---------------------------------------------------------------- start rise ----------------------------------------------------------------
    assign start_rise = start & ~ start_reg;
    always @(posedge clk) begin
        if( ~reset ) start_reg <= 1;
        else start_reg <= start;
    end
    // ---------------------------------------------------------------- clk_divider (for clk_fft) ----------------------------------------------------------------
    always @(posedge clk) begin
        if(~reset)  cnt_ClkDivider <= 0;
        else cnt_ClkDivider <= cnt_ClkDivider + 1;
    end
    assign clk_fft = cnt_ClkDivider[0]; // clk_fft = clk/2
    
    // ---------------------------------------------------------------- addra1 control ---------------------------------------------------------------- 
    always @(posedge clk) begin
        if ( ~reset || fall_out_valid_1 == 1) addra1 <= 0;
        else if ( cnt_FFT1 >= 6 && cnt_FFT1 <= 132 ) addra1 <= addra1 + 1;
        else addra1 <= 0;
    end
    // ---------------------------------------------------------------- ena1, wea1 control -----------------------------------------------------------------
    assign clka1 = ~clk;
    assign ena1 = 1;
    assign wea1 = 0;
    assign dina1 = 32'b0;
    //  ---------------------------------------------------------------- 64 bits input_data_temp_1 ----------------------------------------------------------------
    always @(posedge ~clk) begin
        if(~reset) input_data_temp_1 <= 0;
        else if(cnt_FFT1 >= 8 && cnt_FFT1 <= 135) begin
            if(cnt_FFT1[0] == 0) input_data_temp_1[31:0] <= douta1;
            else if(cnt_FFT1[0] == 1) input_data_temp_1[63:32] <= douta1; 
            else input_data_temp_1 <= 64'b0;
        end 
    end
    
    // ----------------------------------------------------------------  FFT input_valid control ---------------------------------------------------------------- 
    always @(posedge clk) begin
        if( ~reset ) input_valid_1 <= 0;
        else if( cnt_FFT1 >= 8 && cnt_FFT1 <= 135 ) input_valid_1 <= 1;
        else input_valid_1 <= 0;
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
    
    // ---------------------------------------------------------------- valid rise & fall ----------------------------------------------------------------
    assign fall_input_valid_1 = ~input_valid_1 &&  input_valid_reg;
    assign rise_out_valid_1 = out_valid_1 &&  ~out_valid_reg;
    assign fall_out_valid_1 = ~out_valid_1 &&  out_valid_reg;
    always @(posedge clk) begin
        if( ~reset ) begin
            input_valid_reg <= 0;
            out_valid_reg <= 0;
        end
        else begin
            input_valid_reg <= input_valid_1;
            out_valid_reg <= out_valid_1;
        end
    end
    
    xfft_0 FFT1 (
        .aclk(clk_fft),
        .aresetn(rst_fft),
        .s_axis_config_tdata(config_data),
        .s_axis_config_tvalid(config_valid),
        .s_axis_config_tready(config_ready),
        .s_axis_data_tdata(input_data_temp_1),
        .s_axis_data_tvalid(input_valid_1),
        .s_axis_data_tready(data_ready),
        .s_axis_data_tlast(input_last_1),
        .m_axis_data_tdata(out_data_1),
        .m_axis_data_tvalid(out_valid_1),
        .m_axis_data_tlast(out_last_1),
        .m_axis_data_tready(input_ready),
        .event_frame_started(event_frame_started_1),
        .event_tlast_unexpected(event_tlast_unexpected_1),
        .event_tlast_missing(event_tlast_missing_1),
        .event_data_in_channel_halt(event_data_in_channel_halt_1)
    );
endmodule
