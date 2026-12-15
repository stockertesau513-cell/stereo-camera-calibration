#include <iostream>
#include <iomanip>
#include <Eigen/Dense>
#include <ceres/ceres.h>

// 定义残差函数
struct CostFunctor
{
    template <typename T>
    bool operator()(
        const T* const x,
        T* residual) const
    {
        residual[0] = x[0] - T(10.0);

        return true;
    }
};

int main()
{
    // 1. 测试Eigen矩阵运算
    Eigen::Matrix3d A =
        Eigen::Matrix3d::Identity();

    Eigen::Vector3d v(1, 2, 3);

    std::cout << "===== Eigen Test =====\n";

    std::cout << "Matrix A:\n"
              << A << '\n';

    std::cout << "A * v:\n"
              << A * v << '\n';

    // 2. 设置待优化参数
    double x = 0.0;

    std::cout << "\n===== Ceres Test =====\n";

    std::cout << "Initial x: "
              << x << '\n';

    // 3. 创建优化问题
    ceres::Problem problem;

    // 4. 定义残差块及自动求导
    auto* costFunction =
        new ceres::AutoDiffCostFunction<
            CostFunctor, 1, 1>(
                new CostFunctor
        );

    problem.AddResidualBlock(
        costFunction,
        nullptr,
        &x
    );

    // 5. 设置求解器
    ceres::Solver::Options options;

    options.linear_solver_type =
        ceres::DENSE_QR;

    options.minimizer_progress_to_stdout =
        true;

    // 6. 执行优化
    ceres::Solver::Summary summary;

    ceres::Solve(
        options,
        &problem,
        &summary
    );

    // 7. 输出优化结果
    std::cout << summary.BriefReport()
              << '\n';

    std::cout << std::fixed
              << std::setprecision(9);

    std::cout << "Optimized x: "
              << x << '\n';

    return summary.IsSolutionUsable() ? 0 : 1;
}
