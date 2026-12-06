template <class Compact, class Stock>
cudaError_t capture_index_route(IndexPlan plan, cudaStream_t stream, cudaGraph_t parent,
                                const cudaGraphNode_t* dependencies, const cudaGraphEdgeData* edges,
                                size_t count, Compact&& compact, Stock&& stock) {
    cudaGraphConditionalHandle handle{};
    auto status = cudaGraphConditionalHandleCreate(&handle, parent, 0, 0);
    if (status != cudaSuccess) {
        return status;
    }
    cudaGraphNodeParams select{};
    select.type = cudaGraphNodeTypeKernel;
    select.kernel.func = reinterpret_cast<void*>(choose_index_selector);
    select.kernel.gridDim = 1;
    select.kernel.blockDim = cluster_threads;
    void* arguments[] = {&handle, &plan.spans, &plan.rows, &plan.max_visible};
    select.kernel.kernelParams = arguments;
    cudaGraphNode_t predicate{};
    status = cudaGraphAddNode(&predicate, parent, dependencies, edges, count, &select);
    if (status != cudaSuccess) {
        return status;
    }

    cudaGraphNodeParams branch{};
    branch.type = cudaGraphNodeTypeConditional;
    branch.conditional.handle = handle;
    branch.conditional.type = cudaGraphCondTypeSwitch;
    branch.conditional.size = 2;
    cudaGraphNode_t dispatch{};
    status = cudaGraphAddNode(&dispatch, parent, &predicate, nullptr, 1, &branch);
    cudaStream_t body_stream{};
    if (status == cudaSuccess) {
        status = cudaStreamCreateWithFlags(&body_stream, cudaStreamNonBlocking);
    }
    const auto capture_body = [&](cudaGraph_t body, auto&& enqueue) {
        auto result = cudaStreamBeginCaptureToGraph(body_stream, body, nullptr, nullptr, 0,
                                                    cudaStreamCaptureModeThreadLocal);
        if (result != cudaSuccess) {
            return result;
        }
        const auto launch = enqueue(body_stream);
        cudaGraph_t captured{};
        result = cudaStreamEndCapture(body_stream, &captured);
        if (result != cudaSuccess) {
            return result;
        }
        return captured == body ? launch : cudaErrorUnknown;
    };
    if (status == cudaSuccess) {
        status = capture_body(branch.conditional.phGraph_out[0], compact);
    }
    if (status == cudaSuccess) {
        status = capture_body(branch.conditional.phGraph_out[1], stock);
    }
    if (body_stream != nullptr) {
        const auto destroy = cudaStreamDestroy(body_stream);
        if (status == cudaSuccess) {
            status = destroy;
        }
    }
    if (status == cudaSuccess) {
        status = cudaStreamUpdateCaptureDependencies(stream, &dispatch, nullptr, 1,
                                                     cudaStreamSetCaptureDependencies);
    }
    if (status != cudaSuccess) {
        if (dispatch != nullptr && cudaGraphDestroyNode(dispatch) != cudaSuccess) {
            return cudaErrorStreamCaptureInvalidated;
        }
        if (cudaGraphDestroyNode(predicate) != cudaSuccess) {
            return cudaErrorStreamCaptureInvalidated;
        }
    }
    return status;
}

bool compact_index_plan(const IndexPlan& plan, float weight_scale) {
    static const bool supported = [] {
        int driver = 0;
        return cudaDriverGetVersion(&driver) == cudaSuccess && driver >= 13000;
    }();
    if (!supported || plan.rows < 6 || plan.rows > 144 || plan.heads != 32 || plan.top_k != 512 ||
        plan.candidates != nullptr || plan.physical_map_offset >= 0 || !plan.paged64_keys ||
        plan.physical_page_count <= 0 || plan.keys == nullptr || plan.pages == nullptr ||
        weight_scale != 1.0F / 64.0F) {
        return false;
    }
    return plan.candidate_output != nullptr
               ? plan.candidate_count == max_candidate_blocks && plan.page_rows == 256 &&
                     plan.max_visible == max_index_visible
               : plan.candidate_count == 0 && plan.page_rows == 128 &&
                     plan.max_visible == max_index_visible / 2;
}

bool configure_compact_producer() {
    int device = 0;
    int supported = 0;
    return cudaGetDevice(&device) == cudaSuccess &&
           cudaDeviceGetAttribute(&supported, cudaDevAttrClusterLaunch, device) == cudaSuccess &&
           supported != 0 &&
           cudaFuncSetAttribute(select_index_cluster, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                rows_per_block * sizeof(uint32_t)) == cudaSuccess;
}
