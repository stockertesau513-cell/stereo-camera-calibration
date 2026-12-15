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

    
    // 7. 读取已标定的左右相机内参
    cv::FileStorage fs(
        "stereo_intrinsics.yaml",
        cv::FileStorage::READ
    );

    if (!fs.isOpened())
    {
        std::cerr << "Cannot open intrinsics YAML\n";
        return 2;
    }

    cv::Mat K1, D1, K2, D2;

    fs["K1"] >> K1;
    fs["D1"] >> D1;
    fs["K2"] >> K2;
    fs["D2"] >> D2;

    fs.release();

    if (K1.size() != cv::Size(3, 3) ||
        K2.size() != cv::Size(3, 3) ||
        D1.total() != 5 ||
        D2.total() != 5)
    {
        std::cerr << "Invalid camera parameters\n";
        return 3;
    }

    std::cout << "\nIntrinsics loaded successfully!\n";

    // 8. 定义双目标定输出参数
    cv::Mat R, T, E, F;

    // 9. 固定内参，求解双目外参
    double rmsStereo = cv::stereoCalibrate(
        objectPoints,
        leftImagePoints,
        rightImagePoints,
        K1, D1,
        K2, D2,
        imageSize,
        R, T, E, F,
        cv::CALIB_FIX_INTRINSIC,
        cv::TermCriteria(
            cv::TermCriteria::COUNT |
            cv::TermCriteria::EPS,
            100,
            1e-7
        )
    );

    // 10. 计算双目基线长度
    double baseline = cv::norm(T);

    // 11. 检查旋转矩阵
    double detR = cv::determinant(R);

    double orthogonalError = cv::norm(
        R.t() * R - cv::Mat::eye(3, 3, CV_64F)
    );

    // 12. 输出实验结果
    std::cout << std::fixed
              << std::setprecision(9);

    std::cout << "\n===== Stereo Calibration =====\n";

    std::cout << "Valid pairs: "
              << objectPoints.size() << '\n';

    std::cout << "Stereo RMS: "
              << rmsStereo << " px\n";

    std::cout << "\nRotation matrix R:\n"
              << R << '\n';

    std::cout << "\nTranslation vector T:\n"
              << T << '\n';

    std::cout << "\nEssential matrix E:\n"
              << E << '\n';

    std::cout << "\nFundamental matrix F:\n"
              << F << '\n';

    std::cout << "\nBaseline: "
              << baseline << " squares\n";

    std::cout << "det(R): "
              << detR << '\n';

    std::cout << "Orthogonality error: "
              << orthogonalError << '\n';

    // 13. 保存双目标定参数
    cv::FileStorage out(
        "stereo_calibration.yaml",
        cv::FileStorage::WRITE
    );

    if (!out.isOpened())
    {
        std::cerr << "Cannot save calibration YAML\n";
        return 4;
    }

    out << "image_width" << imageSize.width;
    out << "image_height" << imageSize.height;
    out << "square_size" << squareSize;

    out << "K1" << K1;
    out << "D1" << D1;
    out << "K2" << K2;
    out << "D2" << D2;

    out << "R" << R;
    out << "T" << T;
    out << "E" << E;
    out << "F" << F;

    out << "baseline" << baseline;
    out << "rms_stereo" << rmsStereo;

    out << "valid_pairs"
        << static_cast<int>(objectPoints.size());

    out.release();

    std::cout << "\nSaved: stereo_calibration.yaml\n";

    return 0;
}
