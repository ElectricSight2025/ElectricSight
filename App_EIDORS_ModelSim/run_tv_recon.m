%% Step 1: 创建匹配你 GUI 设置的 forward model
imdl_tmp = mk_common_model('a2c2', 16);  % 模型结构与 GUI 相符
fmdl = imdl_tmp.fwd_model;
 % 2D 圆形 + 16 电极
fmdl.stimulation = mk_stim_patterns(16, 1, '{op}', '{ad}', {'meas_current'}, 1e-4);  % 0.0001 mA

%% Step 2: 创建 inverse model 并设置为 TV 重建
imdl = mk_inverse_model(fmdl);
imdl.solve = @inv_solve_TV_pdipm;
imdl.prior = @prior_TV;
imdl.hyperparameter.value = 1e-2;

%% Step 3: 加载你已有的数据
load('ng 2D_sim_results709.mat');  % 含 X, X_h

vi = eidors_obj('data', 'vi'); vi.meas = X;
vh = eidors_obj('data', 'vh'); vh.meas = X_h;
vi.fwd_model = fmdl;
vh.fwd_model = fmdl;

%% Step 4: 执行 TV 重建
img_tv = inv_solve(imdl, vh, vi);

%% Step 5: 显示图像并导出
figure; show_fem(img_tv); title('TV 重建图像');
sigma_tv = img_tv.elem_data;
