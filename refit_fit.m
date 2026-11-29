function refit_fit(K, run, outroot)
% Refit the HMM on the 39 participants with the amplitude envelope taken ONCE.
%
% The saved Preproc_Outputs data are already Hilbert envelopes (hmmpreprocess ran with
% onpower = 1), so onpower is 0 here; HMM_Compute.m and kseries_fit.m set it to 1, which
% took the envelope of the standardised envelope. Everything else matches K7_2. Each
% participant's envelopes are standardised before inference (standardise = 1, the default,
% set explicitly).
%
% Saved per run, small enough for the lab volume: state means and covariances, per-participant
% fractional occupancy (Gamma), the Viterbi path, and Xi summed over each participant's
% transitions (participants x K x K), from which the transition matrices, stationary
% occupancy, transitions into each state and the entropy rate are derived.
addpath(genpath('/imaging/astle/HMM_Dissertation/Scripts/HMM-MAR-master/'));
rng(run, 'twister');

[data, T, ids] = kseries_load();

options = struct();
options.K = K;
options.verbose = 1;
options.Fs = 250;
options.order = 0;
options.zeromean = 0;
options.covtype = 'full';
options.onpower = 0;        % the data are already envelopes
options.standardise = 1;    % per participant, as in K7_2
options.useParallel = 0;

tic;
[hmm, Gamma, Xi, vpath, ~, ~, fehist] = hmmmar(data, T, options);
elapsed_s = toc;
fe_recomputed = hmmfe(data, T, hmm, Gamma, Xi);

% Xi holds one row per transition: each participant contributes sum(T{n} - 1) rows.
N = numel(T);
xi_sum = zeros(N, K, K);
row = 0;
for n = 1:N
    r = sum(T{n} - 1);
    xi_sum(n, :, :) = sum(Xi(row + 1:row + r, :, :), 1);
    row = row + r;
end
assert(row == size(Xi, 1), 'Xi rows (%d) do not match sum(T - 1) (%d)', size(Xi, 1), row);
clear Xi

ndim = size(data{1}, 2);
means = zeros(K, ndim);
covs = zeros(K, ndim, ndim);
for k = 1:K
    means(k, :) = getMean(hmm, k);
    covs(k, :, :) = getFuncConn(hmm, k);
end
fo = getFractionalOccupancy(Gamma, T, hmm.train, 2);   % participants x K
clear Gamma
fe_final = fehist(end);
cycles = numel(fehist);
vpath = uint8(vpath);
Tsub = cellfun(@sum, T);

outdir = fullfile(outroot, sprintf('K%02d_run%d', K, run));
if ~exist(outdir, 'dir'), mkdir(outdir); end
save(fullfile(outdir, 'summary.mat'), 'K', 'run', 'means', 'covs', 'fo', 'fehist', ...
     'fe_final', 'fe_recomputed', 'cycles', 'elapsed_s', 'vpath', 'Tsub', 'ids', ...
     'xi_sum', '-v7.3');
save(fullfile(outdir, 'hmm.mat'), 'hmm', '-v7');
fprintf('K=%d run=%d (single envelope): free energy %.6g (recomputed %.6g), %d cycles, %.1f h\n', ...
        K, run, fe_final, fe_recomputed, cycles, elapsed_s / 3600);
end
