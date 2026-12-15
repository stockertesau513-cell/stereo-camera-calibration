#include <fstream>
#include <random>
#include <numeric>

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

    
    
    
    // 7. 读取原始标定参数
    cv::FileStorage fs(
        "stereo_calibration.yaml",
        cv::FileStorage::READ
    );

    if (!fs.isOpened())
        return 1;

    cv::Mat K1, D1, K2, D2, R, T;

    fs["K1"] >> K1;
    fs["D1"] >> D1;
    fs["K2"] >> K2;
    fs["D2"] >> D2;
    fs["R"] >> R;
    fs["T"] >> T;

    fs.release();

    Camera leftCamera(K1, D1);
    Camera rightCamera(K2, D2);

    // 8. 初始化双目外参
    cv::Mat rvec;
    cv::Rodrigues(R, rvec);

    std::array<double, 6> initialStereo;

    for (int i = 0; i < 3; i++)
    {
        initialStereo[i] = rvec.at<double>(i);
        initialStereo[i + 3] = T.at<double>(i);
    }

    // 初始化棋盘格位姿
    std::vector<std::array<double, 6>>
        initialPoses(objectPoints.size());

    for (size_t i = 0; i < objectPoints.size(); i++)
    {
        cv::Mat rv, tv;

        if (!cv::solvePnP(
            objectPoints[i],
            leftImagePoints[i],
            K1, D1, rv, tv))
        {
            std::cerr << "PnP failed\n";
            return 2;
        }

        for (int j = 0; j < 3; j++)
        {
            initialPoses[i][j] = rv.at<double>(j);
            initialPoses[i][j + 3] = tv.at<double>(j);
        }
    }

    // 9. 创建异常观测
    auto corruptedRight = rightImagePoints;

    int totalRight = static_cast<int>(
        objectPoints.size() * 54
    );

    int outlierCount = static_cast<int>(
        totalRight * 0.05
    );

    std::vector<int> indices(totalRight);

    std::iota(indices.begin(), indices.end(), 0);

    // 固定随机种子，保证实验可复现
    std::mt19937 generator(42);

    std::shuffle(
        indices.begin(), indices.end(), generator
    );

    std::vector<bool> outlierMask(totalRight, false);

    for (int i = 0; i < outlierCount; i++)
    {
        int index = indices[i];

        int pair = index / 54;
        int point = index % 54;

        corruptedRight[pair][point].x += 20.0f;
        corruptedRight[pair][point].y -= 15.0f;

        outlierMask[index] = true;
    }

    std::cout << "\n===== Experiment Settings =====\n";

    std::cout << "Right observations: "
              << totalRight << '\n';

    std::cout << "Injected outliers: "
              << outlierCount << '\n';

    std::cout << "Outlier displacement: 25 px\n";
    std::cout << "Loss scale: 1 px\n";

    // 10. 创建实验数据文件
    std::ofstream csv("robust_results.csv");

    if (!csv.is_open())
        return 3;

    csv << "Method,Outliers,Observed_RMS,Clean_RMS,"
           "Inlier_RMS,Rotation_Change_deg,"
           "Translation_Change,Baseline\n";

    // 11. 运行四组对照实验
    for (int experiment = 0; experiment < 4; experiment++)
    {
        // 每次恢复相同初始参数
        auto stereo = initialStereo;
        auto poses = initialPoses;

        const auto& observedRight =
            experiment == 0
            ? rightImagePoints
            : corruptedRight;

        std::string name;

        ceres::LossFunction* loss = nullptr;

        if (experiment == 0)
            name = "A_Clean_L2";

        if (experiment == 1)
            name = "B_Outlier_L2";

        if (experiment == 2)
        {
            name = "C_Outlier_Huber";
            loss = new ceres::HuberLoss(1.0);
        }

        if (experiment == 3)
        {
            name = "D_Outlier_Cauchy";
            loss = new ceres::CauchyLoss(1.0);
        }

        ceres::Problem problem;

        int observations = 0;

        for (size_t i = 0; i < objectPoints.size(); i++)
        {
            for (size_t j = 0; j < objectPoints[i].size(); j++)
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
                    loss,
                    poses[i].data()
                );

                auto* rightCost =
                    new ceres::AutoDiffCostFunction<
                        RightResidual, 2, 6, 6>(
                        new RightResidual{
                            objectPoints[i][j],
                            observedRight[i][j],
                            rightCamera
                        }
                    );

                problem.AddResidualBlock(
                    rightCost,
                    loss,
                    poses[i].data(),
                    stereo.data()
                );

                observations += 2;
            }
        }

        ceres::Solver::Options options;

        options.linear_solver_type = ceres::DENSE_QR;
        options.max_num_iterations = 100;

        options.function_tolerance = 1e-10;
        options.gradient_tolerance = 1e-10;
        options.parameter_tolerance = 1e-10;

        options.minimizer_progress_to_stdout = false;

        ceres::Solver::Summary summary;

        ceres::Solve(options, &problem, &summary);

        if (!summary.IsSolutionUsable())
        {
            std::cerr << name << ": Optimization failed\n";
            return 4;
        }

        // 12. 使用统一的非加权误差进行评价
        double observedSum = 0.0;
        double cleanSum = 0.0;
        double inlierSum = 0.0;

        int inlierCount = 0;

        for (size_t i = 0; i < objectPoints.size(); i++)
        {
            for (size_t j = 0; j < objectPoints[i].size(); j++)
            {
                double residual[2];

                LeftResidual left{
                    objectPoints[i][j],
                    leftImagePoints[i][j],
                    leftCamera
                };

                left(poses[i].data(), residual);

                double error =
                    residual[0]*residual[0] +
                    residual[1]*residual[1];

                observedSum += error;
                cleanSum += error;
                inlierSum += error;
                inlierCount++;

                // 当前实验观测误差
                RightResidual observed{
                    objectPoints[i][j],
                    observedRight[i][j],
                    rightCamera
                };

                observed(
                    poses[i].data(),
                    stereo.data(),
                    residual
                );

                observedSum +=
                    residual[0]*residual[0] +
                    residual[1]*residual[1];

                // 原始未污染数据上的误差
                RightResidual clean{
                    objectPoints[i][j],
                    rightImagePoints[i][j],
                    rightCamera
                };

                clean(
                    poses[i].data(),
                    stereo.data(),
                    residual
                );

                error =
                    residual[0]*residual[0] +
                    residual[1]*residual[1];

                cleanSum += error;

                // 只统计未被选中注入异常的观测
                if (!outlierMask[i*54+j])
                {
                    inlierSum += error;
                    inlierCount++;
                }
            }
        }

        double observedRMS =
            std::sqrt(observedSum / observations);

        double cleanRMS =
            std::sqrt(cleanSum / observations);

        double inlierRMS =
            std::sqrt(inlierSum / inlierCount);

        // 13. 计算外参变化
        cv::Mat rv =
            (cv::Mat_<double>(3, 1) <<
                stereo[0], stereo[1], stereo[2]);

        cv::Mat optimizedR;

        cv::Rodrigues(rv, optimizedR);

        cv::Mat optimizedT =
            (cv::Mat_<double>(3, 1) <<
                stereo[3], stereo[4], stereo[5]);

        cv::Mat deltaR = optimizedR * R.t();
        cv::Mat deltaRvec;

        cv::Rodrigues(deltaR, deltaRvec);

        double rotationChange =
            cv::norm(deltaRvec) * 180.0 / CV_PI;

        double translationChange =
            cv::norm(optimizedT - T);

        double baseline = cv::norm(optimizedT);

        // 14. 输出实验结果
        std::cout << std::fixed
                  << std::setprecision(9);

        std::cout << "\n===== " << name << " =====\n";

        std::cout << summary.BriefReport() << '\n';

        std::cout << "Observed RMS: "
                  << observedRMS << " px\n";

        std::cout << "Clean RMS: "
                  << cleanRMS << " px\n";

        std::cout << "Inlier RMS: "
                  << inlierRMS << " px\n";

        std::cout << "Rotation change: "
                  << rotationChange << " deg\n";

        std::cout << "Translation change: "
                  << translationChange << " squares\n";

        std::cout << "Baseline: "
                  << baseline << " squares\n";

        csv << std::setprecision(12)
            << name << ","
            << (experiment == 0 ? 0 : outlierCount) << ","
            << observedRMS << ","
            << cleanRMS << ","
            << inlierRMS << ","
            << rotationChange << ","
            << translationChange << ","
            << baseline << '\n';
    }

    csv.close();

    std::cout << "\nSaved: robust_results.csv\n";

    return 0;
}
