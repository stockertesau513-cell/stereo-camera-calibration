
#include <opencv2/opencv.hpp>
#include <ceres/ceres.h>
#include <ceres/rotation.h>
#include <array>
#include <cmath>

// 固定相机内参与畸变参数
struct Camera
{
    double fx, fy, cx, cy;
    double k1, k2, p1, p2, k3;

    Camera(const cv::Mat& K, const cv::Mat& D)
    {
        fx = K.at<double>(0, 0);
        fy = K.at<double>(1, 1);
        cx = K.at<double>(0, 2);
        cy = K.at<double>(1, 2);

        cv::Mat d = D.reshape(1, 1);

        k1 = d.at<double>(0, 0);
        k2 = d.at<double>(0, 1);
        p1 = d.at<double>(0, 2);
        p2 = d.at<double>(0, 3);
        k3 = d.at<double>(0, 4);
    }

    // 三维相机坐标投影至二维像素坐标
    template <typename T>
    void project(const T* point, T* pixel) const
    {
        T x = point[0] / point[2];
        T y = point[1] / point[2];

        T r2 = x*x + y*y;
        T r4 = r2*r2;
        T r6 = r4*r2;

        T radial = T(1.0)
                 + T(k1)*r2
                 + T(k2)*r4
                 + T(k3)*r6;

        T xd = x*radial
             + T(2.0*p1)*x*y
             + T(p2)*(r2 + T(2.0)*x*x);

        T yd = y*radial
             + T(p1)*(r2 + T(2.0)*y*y)
             + T(2.0*p2)*x*y;

        pixel[0] = T(fx)*xd + T(cx);
        pixel[1] = T(fy)*yd + T(cy);
    }
};

// 左相机重投影残差
struct LeftResidual
{
    cv::Point3f point;
    cv::Point2f observed;
    Camera camera;

    template <typename T>
    bool operator()(
        const T* const pose,
        T* residual) const
    {
        T p[3] = {
            T(point.x),
            T(point.y),
            T(point.z)
        };

        T pc[3];

        ceres::AngleAxisRotatePoint(
            pose, p, pc
        );

        for (int i = 0; i < 3; i++)
            pc[i] += pose[i + 3];

        T pixel[2];

        camera.project(pc, pixel);

        residual[0] = pixel[0] - T(observed.x);
        residual[1] = pixel[1] - T(observed.y);

        return true;
    }
};

// 右相机重投影残差
struct RightResidual
{
    cv::Point3f point;
    cv::Point2f observed;
    Camera camera;

    template <typename T>
    bool operator()(
        const T* const pose,
        const T* const stereo,
        T* residual) const
    {
        T p[3] = {
            T(point.x),
            T(point.y),
            T(point.z)
        };

        T pLeft[3];

        ceres::AngleAxisRotatePoint(
            pose, p, pLeft
        );

        for (int i = 0; i < 3; i++)
            pLeft[i] += pose[i + 3];

        T pRight[3];

        ceres::AngleAxisRotatePoint(
            stereo, pLeft, pRight
        );

        for (int i = 0; i < 3; i++)
            pRight[i] += stereo[i + 3];

        T pixel[2];

        camera.project(pRight, pixel);

        residual[0] = pixel[0] - T(observed.x);
        residual[1] = pixel[1] - T(observed.y);

        return true;
    }
};
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <iomanip>
#include <algorithm>

const cv::Size boardSize(9, 6);
const cv::Size imageSize(640, 480);

// 棋盘格边长暂设为1个单位
const float squareSize = 1.0f;

// 双检测器机制
bool detectCorners(
    const cv::Mat& image,
    std::vector<cv::Point2f>& corners)
{
    bool found = cv::findChessboardCornersSB(
        image, boardSize, corners,
        cv::CALIB_CB_EXHAUSTIVE |
        cv::CALIB_CB_ACCURACY
    );

    if (found && corners.size() == 54)
        return true;

    corners.clear();

    found = cv::findChessboardCorners(
        image, boardSize, corners,
        cv::CALIB_CB_ADAPTIVE_THRESH |
        cv::CALIB_CB_NORMALIZE_IMAGE
    );

    if (found && corners.size() == 54)
    {
        cv::cornerSubPix(
            image, corners,
            cv::Size(11, 11),
            cv::Size(-1, -1),
            cv::TermCriteria(
                cv::TermCriteria::EPS |
                cv::TermCriteria::MAX_ITER,
                30, 0.01
            )
        );

        return true;
    }

    return false;
}

int main()
{
    // 1. 图像编号
    std::vector<std::string> ids = {
        "01", "02", "03", "04", "05",
        "06", "07", "08", "09",
        "11", "12", "13", "14"
    };

    // 2. 生成棋盘格三维坐标
    std::vector<cv::Point3f> boardPoints;

    for (int y = 0; y < boardSize.height; y++)
    {
        for (int x = 0; x < boardSize.width; x++)
        {
            boardPoints.emplace_back(
                x * squareSize,
                y * squareSize,
                0.0f
            );
        }
    }

    // 3. 存储标定数据
    std::vector<std::vector<cv::Point3f>>
        objectPoints;

    std::vector<std::vector<cv::Point2f>>
        leftImagePoints;

    std::vector<std::vector<cv::Point2f>>
        rightImagePoints;

    // 4. 批量读取左右图像
    for (const auto& id : ids)
    {
        cv::Mat left = cv::imread(
            "data/left" + id + ".jpg",
            cv::IMREAD_GRAYSCALE
        );

        cv::Mat right = cv::imread(
            "data/right" + id + ".jpg",
            cv::IMREAD_GRAYSCALE
        );

        if (left.empty() || right.empty() ||
            left.size() != imageSize ||
            right.size() != imageSize)
        {
            std::cout << "Pair " << id
                      << ": Image error\n";
            continue;
        }

        std::vector<cv::Point2f> leftCorners;
        std::vector<cv::Point2f> rightCorners;

        if (!detectCorners(left, leftCorners) ||
            !detectCorners(right, rightCorners))
        {
            std::cout << "Pair " << id
                      << ": Detection failed\n";
            continue;
        }

        // 5. 检查并修复角点排列方向
        cv::Point2f leftRow =
            leftCorners[8] - leftCorners[0];

        cv::Point2f rightRow =
            rightCorners[8] - rightCorners[0];

        cv::Point2f leftCol =
            leftCorners[45] - leftCorners[0];

        cv::Point2f rightCol =
            rightCorners[45] - rightCorners[0];

        double rowDot = leftRow.dot(rightRow);
        double colDot = leftCol.dot(rightCol);

        if (rowDot < 0 && colDot < 0)
        {
            std::reverse(
                rightCorners.begin(),
                rightCorners.end()
            );

            std::cout << "Pair " << id
                      << ": Order corrected\n";
        }
        else if (rowDot <= 0 || colDot <= 0)
        {
            std::cout << "Pair " << id
                      << ": Order warning, skipped\n";
            continue;
        }
        else
        {
            std::cout << "Pair " << id
                      << ": OK\n";
        }

        // 6. 保存有效标定数据
        objectPoints.push_back(boardPoints);
        leftImagePoints.push_back(leftCorners);
        rightImagePoints.push_back(rightCorners);
    }

    if (objectPoints.size() < 3)
    {
        std::cerr << "Not enough valid pairs\n";
        return 1;
    }

    
    
    // 7. 读取OpenCV双目标定结果
    cv::FileStorage fs(
        "stereo_calibration.yaml",
        cv::FileStorage::READ
    );

    if (!fs.isOpened())
    {
        std::cerr << "Cannot open YAML\n";
        return 2;
    }

    cv::Mat K1, D1, K2, D2, R, T;

    double opencvRMS;

    fs["K1"] >> K1;
    fs["D1"] >> D1;
    fs["K2"] >> K2;
    fs["D2"] >> D2;
    fs["R"] >> R;
    fs["T"] >> T;
    fs["rms_stereo"] >> opencvRMS;

    fs.release();

    Camera leftCamera(K1, D1);
    Camera rightCamera(K2, D2);

    // 8. 初始化双目外参
    cv::Mat rvec;
    cv::Rodrigues(R, rvec);

    std::array<double, 6> stereo;

    for (int i = 0; i < 3; i++)
    {
        stereo[i] = rvec.at<double>(i);
        stereo[i + 3] = T.at<double>(i);
    }

    // 9. 初始化各组棋盘格位姿
    std::vector<std::array<double, 6>>
        poses(objectPoints.size());

    for (size_t i = 0;
         i < objectPoints.size(); i++)
    {
        cv::Mat rv, tv;

        bool ok = cv::solvePnP(
            objectPoints[i],
            leftImagePoints[i],
            K1, D1,
            rv, tv
        );

        if (!ok)
        {
            std::cerr << "PnP failed\n";
            return 3;
        }

        for (int j = 0; j < 3; j++)
        {
            poses[i][j] = rv.at<double>(j);
            poses[i][j + 3] = tv.at<double>(j);
        }
    }

    // 10. 创建Ceres优化问题
    ceres::Problem problem;

    int observations = 0;

    for (size_t i = 0;
         i < objectPoints.size(); i++)
    {
        for (size_t j = 0;
             j < objectPoints[i].size(); j++)
        {
            auto* leftCost =
                new ceres::AutoDiffCostFunction<
                    LeftResidual, 2, 6>(
                    new LeftResidual{
                        objectPoints[i][j],
                        leftImagePoints[i][j],
                        leftCamera
                    }
                );

            problem.AddResidualBlock(
                leftCost,
                nullptr,
                poses[i].data()
            );

            auto* rightCost =
                new ceres::AutoDiffCostFunction<
                    RightResidual, 2, 6, 6>(
                    new RightResidual{
                        objectPoints[i][j],
                        rightImagePoints[i][j],
                        rightCamera
                    }
                );

            problem.AddResidualBlock(
                rightCost,
                nullptr,
                poses[i].data(),
                stereo.data()
            );

            observations += 2;
        }
    }

    // 11. 配置求解器
    ceres::Solver::Options options;

    options.linear_solver_type =
        ceres::DENSE_QR;

    options.max_num_iterations = 100;

    options.function_tolerance = 1e-10;
    options.gradient_tolerance = 1e-10;
    options.parameter_tolerance = 1e-10;

    options.minimizer_progress_to_stdout = true;

    // 12. 开始优化
    ceres::Solver::Summary summary;

    ceres::Solve(options, &problem, &summary);

    std::cout << summary.BriefReport() << '\n';

    if (!summary.IsSolutionUsable())
    {
        std::cerr << "Optimization failed\n";
        return 4;
    }

    // 13. 计算优化前后RMS
    double initialRMS = std::sqrt(
        2.0 * summary.initial_cost / observations
    );

    double finalRMS = std::sqrt(
        2.0 * summary.final_cost / observations
    );

    // 14. 恢复旋转矩阵和平移向量
    cv::Mat optimizedRvec =
        (cv::Mat_<double>(3, 1) <<
            stereo[0], stereo[1], stereo[2]);

    cv::Mat optimizedR;

    cv::Rodrigues(
        optimizedRvec,
        optimizedR
    );

    cv::Mat optimizedT =
        (cv::Mat_<double>(3, 1) <<
            stereo[3], stereo[4], stereo[5]);

    // 15. 输出结果
    std::cout << std::fixed
              << std::setprecision(9);

    std::cout << "\n===== Ceres Stereo Optimization =====\n";

    std::cout << "Valid pairs: "
              << objectPoints.size() << '\n';

    std::cout << "Observations: "
              << observations << '\n';

    std::cout << "OpenCV RMS: "
              << opencvRMS << " px\n";

    std::cout << "Initial Ceres RMS: "
              << initialRMS << " px\n";

    std::cout << "Final Ceres RMS: "
              << finalRMS << " px\n";

    std::cout << "\nOptimized R:\n"
              << optimizedR << '\n';

    std::cout << "\nOptimized T:\n"
              << optimizedT << '\n';

    std::cout << "Original baseline: "
              << cv::norm(T) << " squares\n";

    std::cout << "Optimized baseline: "
              << cv::norm(optimizedT)
              << " squares\n";

    std::cout << "Translation change: "
              << cv::norm(optimizedT - T)
              << " squares\n";

    // 16. 保存优化结果
    cv::FileStorage out(
        "ceres_calibration.yaml",
        cv::FileStorage::WRITE
    );

    if (!out.isOpened())
        return 5;

    out << "K1" << K1;
    out << "D1" << D1;
    out << "K2" << K2;
    out << "D2" << D2;
    out << "R" << optimizedR;
    out << "T" << optimizedT;
    out << "square_size" << squareSize;
    out << "rms_ceres" << finalRMS;
    out << "rms_opencv" << opencvRMS;

    out.release();

    std::cout << "Saved: ceres_calibration.yaml\n";

    return 0;
}
