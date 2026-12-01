function results = CGSO_All()
% CGSO_All: Comprehensive CGSO implementation with 3D Surface Animation
% Rendered with 3D surf landscape similar to MATLAB surface plots.

    clc;
    close all;

    %% 1. Load Data
    load fisheriris
    Xraw = meas;
    y_true = grp2idx(species);

    % Normalize to [0, 1]
    xmin = min(Xraw, [], 1);
    xmax = max(Xraw, [], 1);
    X_scaled = bsxfun(@rdivide, bsxfun(@minus, Xraw, xmin), xmax - xmin);

    %% 2. Experiment Setup
    N_RUNS = 5;
    fn_names = {'F1', 'F2', 'F3'};
    results = struct();

    for fi = 1:numel(fn_names)
        fn = fn_names{fi};
        purity_vals = zeros(N_RUNS, 1);
        entropy_vals = zeros(N_RUNS, 1);
        sse_vals = zeros(N_RUNS, 1);

        for run = 1:N_RUNS
            opts = cgso_default_opts('fitness_fn', fn, 'random_state', run);
            model = cgso_fit(X_scaled, opts, false);

            purity_vals(run) = compute_purity(model.labels, y_true);
            entropy_vals(run) = compute_entropy(model.labels, y_true);
            sse_vals(run) = model.history(end);
        end

        results.(fn).purity_mean = mean(purity_vals);
        results.(fn).entropy_mean = mean(entropy_vals);
        results.(fn).sse_mean = mean(sse_vals);
    end

    %% 3. Demo Run with 3D Surface Animation
    fprintf('Running demo with 3D Surface Animation...\n');
    demo_opts = cgso_default_opts('fitness_fn', 'F1', 'random_state', 42);
    demo_model = cgso_fit(X_scaled, demo_opts, true);

    % Final Static Plots
    plot_clusters_2d(X_scaled, demo_model.labels, demo_model.centroids);
    plot_convergence(demo_model.history);

    disp('Summary of results:');
    disp(results);
end

%% --- Core Functions ---

function opts = cgso_default_opts(varargin)
    opts = struct('n_glowworms', 50, 'max_iter', 50, 'rs', 0.2, ...
        'rho', 0.4, 'gamma', 0.6, 'step_size', 0.05, 'luciferin_init', 5.0, ...
        'fitness_fn', 'F1', 'min_centroids', 1, 'random_state', 42);
    
    for k = 1:2:numel(varargin)
        opts.(varargin{k}) = varargin{k+1};
    end
end

function model = cgso_fit(data, opts, do_plot)
    rng(opts.random_state, 'twister');
    [n, d] = size(data);
    dmin = min(data, [], 1);
    dmax = max(data, [], 1);
    m = opts.n_glowworms;

    % Initial Swarm
    pos = bsxfun(@plus, dmin, bsxfun(@times, rand(m, d), (dmax - dmin)));
    luciferin = opts.luciferin_init * ones(m, 1);

    [cov_cnt, intra] = swarm_coverage(pos, data, opts.rs);
    [cpos, ~] = pick_centroids(pos, cov_cnt, cov_cnt, opts.rs);
    sse = compute_sse(data, cpos);
    inter = compute_interdist(cpos);

    history = zeros(1, opts.max_iter);
    
    % Prepare 3D Surface Plot if requested
    if do_plot
        [coeff, score] = pca(data);
        data2d = score(:,1:2);
        
        % Generate Surface Grid (Meshgrid for 3D Surface)
        gx = linspace(min(data2d(:,1))-0.5, max(data2d(:,1))+0.5, 50);
        gy = linspace(min(data2d(:,2))-0.5, max(data2d(:,2))+0.5, 50);
        [GX, GY] = meshgrid(gx, gy);
        
        % Generate Surface Height Z using KDE/Density
        GZ = zeros(size(GX));
        for r = 1:size(GX,1)
            for c = 1:size(GX,2)
                dists = sqrt((data2d(:,1)-GX(r,c)).^2 + (data2d(:,2)-GY(r,c)).^2);
                GZ(r,c) = sum(exp(-dists.^2 / 0.1));
            end
        end
        
        fig = figure('Color','w','Name','CGSO 3D Surface Animation'); %#ok<NASGU>
        s = surf(GX, GY, GZ, 'EdgeColor', 'k', 'EdgeAlpha', 0.15); %#ok<NASGU>
        colormap(jet);
        shading interp;
        hold on; grid on; axis tight; rotate3d on;
        view(-37.5, 30);
        xlabel('PC 1'); ylabel('PC 2'); zlabel('Fitness / Density');
        
        hGlow = scatter3([], [], [], 40, 'y', 'filled', 'MarkerEdgeColor', 'k');
        hCent = scatter3([], [], [], 180, 'm', 'filled', 'MarkerEdgeColor', 'w', 'LineWidth', 2);
        hTitle = title('CGSO 3D Landscape Initialization');
    end

    for iter = 1:opts.max_iter
        max_intra = max(max(intra), 1e-9);
        fitness = eval_fitness(opts.fitness_fn, cov_cnt, intra, n, max_intra, sse, inter);
        
        luciferin = (1 - opts.rho) * luciferin + opts.gamma * fitness;
        pos = move_swarm(pos, luciferin, opts.rs, opts.step_size, dmin, dmax);

        [cov_cnt, intra] = swarm_coverage(pos, data, opts.rs);
        [cpos, cidx] = pick_centroids(pos, fitness, cov_cnt, opts.rs);

        sse = compute_sse(data, cpos);
        inter = compute_interdist(cpos);
        history(iter) = sse;

        if do_plot
            mu = mean(data, 1);
            pos2d = bsxfun(@minus, pos, mu) * coeff(:,1:2);
            cpos2d = bsxfun(@minus, cpos, mu) * coeff(:,1:2);
            
            posZ = zeros(m, 1);
            for i = 1:m
                dists = sqrt((data2d(:,1)-pos2d(i,1)).^2 + (data2d(:,2)-pos2d(i,2)).^2);
                posZ(i) = sum(exp(-dists.^2 / 0.1)) + 0.05;
            end
            
            cZ = zeros(size(cpos2d,1), 1);
            for i = 1:size(cpos2d,1)
                dists = sqrt((data2d(:,1)-cpos2d(i,1)).^2 + (data2d(:,2)-cpos2d(i,2)).^2);
                cZ(i) = sum(exp(-dists.^2 / 0.1)) + 0.1;
            end
            
            set(hGlow, 'XData', pos2d(:,1), 'YData', pos2d(:,2), 'ZData', posZ);
            set(hCent, 'XData', cpos2d(:,1), 'YData', cpos2d(:,2), 'ZData', cZ);
            set(hTitle, 'String', sprintf('CGSO Iteration: %d / %d | Active Clusters: %d', iter, opts.max_iter, size(cpos,1)));
            
            camorbit(1.2, 0, 'camera');
            drawnow;
            pause(0.04);
        end

        if numel(cidx) <= opts.min_centroids, break; end
    end

    model.centroids = cpos;
    model.labels = assign_labels(data, cpos);
    model.n_clusters = size(cpos, 1);
    model.history = history(1:iter);
end

function pos = move_swarm(pos, luciferin, rs, step_size, dmin, dmax)
    m = size(pos, 1);
    d = size(pos, 2);
    Dmat = squareform(pdist(pos));
    luc_diff = bsxfun(@minus, luciferin', luciferin);
    nbr_mask = (Dmat < rs) & (luc_diff > 0);
    nbr_mask(1:m+1:end) = false;

    for i = 1:m
        nbrs = find(nbr_mask(i, :));
        if isempty(nbrs), continue; end
        
        probs = luc_diff(i, nbrs) / sum(luc_diff(i, nbrs));
        sel = find(cumsum(probs) >= rand(), 1, 'first');
        if isempty(sel), sel = numel(nbrs); end
        j = nbrs(sel);

        diff_vec = pos(j, :) - pos(i, :);
        distij = norm(diff_vec) + 1e-12;
        direction = diff_vec / distij;

        rot_vec = zeros(1, d);
        if d >= 2
            rot_vec(1) = -direction(2);
            rot_vec(2) = direction(1);
        end
        
        total_move = (0.8 * direction) + (0.2 * rot_vec);
        newpos = pos(i, :) + step_size * (total_move / (norm(total_move) + 1e-12));
        pos(i, :) = min(max(newpos, dmin), dmax);
    end
end

%% --- Evaluation & Support Functions ---

function [cov_cnt, intra] = swarm_coverage(pos, data, rs)
    D = pdist2(pos, data);
    mask = D < rs;
    cov_cnt = sum(mask, 2);
    intra = sum(D .* mask, 2);
end

function f = eval_fitness(fn, cov_cnt, intra, n, max_intra, sse, inter)
    eps_val = 1e-9;
    cov_norm = cov_cnt / max(n, 1);
    intra_norm = intra / max_intra;
    switch upper(fn)
        case 'F1'
            f = cov_norm ./ ((sse + eps_val) * (intra_norm + eps_val));
        case 'F2'
            f = (inter + eps_val) * cov_norm ./ (intra_norm + eps_val);
        otherwise
            f = (inter + eps_val) * cov_norm ./ ((sse + eps_val) * (intra_norm + eps_val));
    end
end

function [cpos, cidx] = pick_centroids(pos, rank_vals, cov_cnt, rs)
    m = size(pos, 1);
    d = size(pos, 2);
    [~, order] = sort(rank_vals, 'descend');
    chosen = zeros(m, d);
    cidx = zeros(1, m);
    ns = 0;
    for ii = 1:m
        idx = order(ii);
        if cov_cnt(idx) == 0, continue; end
        if ns > 0
            diffs = bsxfun(@minus, chosen(1:ns, :), pos(idx, :));
            if any(sqrt(sum(diffs.^2, 2)) <= rs), continue; end
        end
        ns = ns + 1;
        chosen(ns, :) = pos(idx, :);
        cidx(ns) = idx;
    end
    if ns == 0
        [~, best] = max(rank_vals);
        cidx = best; chosen(1, :) = pos(best, :); ns = 1;
    end
    cidx = cidx(1:ns);
    cpos = chosen(1:ns, :);
end

function sse = compute_sse(data, centroids)
    if isempty(centroids), sse = 1e9; return; end
    sse = sum(min(pdist2(data, centroids), [], 2).^2);
end

function inter = compute_interdist(centroids)
    if size(centroids, 1) < 2, inter = 0; return; end
    inter = sum(pdist(centroids).^2);
end

function labels = assign_labels(data, centroids)
    [~, labels] = min(pdist2(data, centroids), [], 2);
end

function P = compute_purity(labels_pred, labels_true)
    [~,~,cp] = unique(labels_pred);
    [~,~,ct] = unique(labels_true);
    C = accumarray([cp, ct], 1);
    P = sum(max(C, [], 2)) / numel(labels_pred);
end

function E = compute_entropy(labels_pred, labels_true)
    n = numel(labels_pred);
    [~,~,cp] = unique(labels_pred);
    [~,~,ct] = unique(labels_true);
    q = max(ct);
    C = accumarray([cp, ct], 1);
    sizes = sum(C, 2);
    Pij = bsxfun(@rdivide, C, sizes);
    logP = zeros(size(Pij));
    mask = Pij > 0;
    logP(mask) = log(Pij(mask));
    ej = -sum(Pij .* logP, 2);
    if q > 1, ej = ej / log(q); end
    E = sum((sizes / n) .* ej);
end

%% --- Visual Functions ---

function plot_clusters_2d(data, labels, centroids)
    mu = mean(data, 1);
    if size(data, 2) > 2
        [coeff, score] = pca(data);
        data2d = score(:, 1:2);
        cent2d = bsxfun(@minus, centroids, mu) * coeff(:, 1:2);
    else
        data2d = data; cent2d = centroids;
    end
    figure('Name','Final 2D Clusters');
    gscatter(data2d(:, 1), data2d(:, 2), labels);
    hold on;
    plot(cent2d(:, 1), cent2d(:, 2), 'kx', 'MarkerSize', 12, 'LineWidth', 2);
    title('CGSO Final Clustering Results');
end

function plot_convergence(history)
    figure('Name','Convergence');
    plot(history, 'LineWidth', 2);
    xlabel('Iteration'); ylabel('SSE');
    title('Convergence Curve');
    grid on;
end
