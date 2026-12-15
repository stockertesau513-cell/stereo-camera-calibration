#include <cmath>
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

    
    
    // 7. 读取双目标定参数
    cv::FileStorage fs(
        "stereo_calibration.yaml",
        cv::FileStorage::READ
    );

    if (!fs.isOpened())
    {
        std::cerr << "Cannot open calibration YAML\n";
        return 2;
    }

    cv::Mat K1, D1, K2, D2;
    cv::Mat R, T, E, F;

    fs["K1"] >> K1;
    fs["D1"] >> D1;
    fs["K2"] >> K2;
    fs["D2"] >> D2;
    fs["R"] >> R;
    fs["T"] >> T;
    fs["E"] >> E;
    fs["F"] >> F;

    fs.release();

    // 8. 构造平移向量的反对称矩阵
    double tx = T.at<double>(0);
    double ty = T.at<double>(1);
    double tz = T.at<double>(2);

    cv::Mat Tx = (cv::Mat_<double>(3, 3) <<
         0, -tz,  ty,
        tz,   0, -tx,
       -ty,  tx,   0
    );

    // 9. 独立计算本质矩阵
    cv::Mat Ecalc = Tx * R;

    double errorE = cv::norm(E - Ecalc);

    // 10. 独立计算基础矩阵
    cv::Mat Fcalc =
        K2.inv().t() * Ecalc * K1.inv();

    // 消除基础矩阵的尺度差异
    double alpha =
        F.dot(Fcalc) / Fcalc.dot(Fcalc);

    double errorF =
        cv::norm(F - alpha * Fcalc);

    std::cout << std::fixed
              << std::setprecision(9);

    std::cout << "\n===== Matrix Verification =====\n";

    std::cout << "Essential matrix error: "
              << errorE << '\n';

    std::cout << "Fundamental matrix error: "
              << errorF << '\n';

    // 11. 奇异值分解
    cv::Mat wE, wF;

    cv::SVD::compute(E, wE);
    cv::SVD::compute(F, wF);

    std::cout << "E singular values: "
              << wE.t() << '\n';

    std::cout << "F singular values: "
              << wF.t() << '\n';

    // 12. 将F转换为固定大小矩阵
    cv::Matx33d Fmat;

    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++)
            Fmat(r, c) = F.at<double>(r, c);

    // 本实验要求全部13组有效
    if (leftImagePoints.size() != ids.size())
    {
        std::cerr << "Some pairs were skipped\n";
        return 3;
    }

    double totalSquaredError = 0.0;
    double maxError = 0.0;
    int count = 0;

    std::cout << "\n===== Epipolar Verification =====\n";

    // 13. 遍历每组双目角点
    for (size_t i = 0;
         i < leftImagePoints.size(); i++)
    {
        std::vector<cv::Point2f> leftCorrected;
        std::vector<cv::Point2f> rightCorrected;

        // 对角点坐标进行畸变校正
        cv::undistortPoints(
            leftImagePoints[i],
            leftCorrected,
            K1, D1,
            cv::noArray(), K1
        );

        cv::undistortPoints(
            rightImagePoints[i],
            rightCorrected,
            K2, D2,
            cv::noArray(), K2
        );

        double pairSquaredError = 0.0;

        for (size_t j = 0;
             j < leftCorrected.size(); j++)
        {
            cv::Vec3d pL(
                leftCorrected[j].x,
                leftCorrected[j].y,
                1.0
            );

            cv::Vec3d pR(
                rightCorrected[j].x,
                rightCorrected[j].y,
                1.0
            );

            cv::Vec3d lineR = Fmat * pL;
            cv::Vec3d lineL = Fmat.t() * pR;

            double residual = pR.dot(lineR);

            double denominator =
                lineR[0] * lineR[0] +
                lineR[1] * lineR[1] +
                lineL[0] * lineL[0] +
                lineL[1] * lineL[1];

            if (denominator < 1e-24)
            {
                std::cerr << "Invalid epipolar line\n";
                return 4;
            }

            // Sampson距离的平方根
            double error = std::sqrt(
                residual * residual / denominator
            );

            pairSquaredError += error * error;
            totalSquaredError += error * error;

            maxError = std::max(maxError, error);
            count++;
        }

        double pairRMS = std::sqrt(
            pairSquaredError / leftCorrected.size()
        );

        std::cout << "Pair " << ids[i]
                  << ": " << pairRMS
                  << " px\n";
    }

    double totalRMS = std::sqrt(
        totalSquaredError / count
    );

    std::cout << "\n===== Verification Summary =====\n";

    std::cout << "Corresponding points: "
              << count << '\n';

    std::cout << "Sampson RMS: "
              << totalRMS << " px\n";

    std::cout << "Max Sampson error: "
              << maxError << " px\n";

    return 0;
}
