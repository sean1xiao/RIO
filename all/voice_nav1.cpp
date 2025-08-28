#include <ros/ros.h>
#include <robot_audio/robot_iat.h>
#include <robot_audio/Collect.h>
#include <robot_audio/robot_tts.h>
#include <actionlib/client/simple_action_client.h>
#include "move_base_msgs/MoveBaseAction.h"
#include <iostream>
#include <string>
#include <face_rec/recognition_results.h>
#include <relative_move/SetRelativeMove.h>
#include <ar_pose/Track.h>
#include <geometry_msgs/PoseWithCovarianceStamped.h>
#include <tf/transform_listener.h>
#include <std_srvs/Empty.h>
#include <std_msgs/Empty.h>
#include <cmath>
#include <vector>
#include <dynamic_reconfigure/client.h>
#include <dynamic_reconfigure/IntParameter.h>
#include <dynamic_reconfigure/Reconfigure.h>
#include <dynamic_reconfigure/Config.h>
using namespace std;

struct Point {
    float x;  //x坐标
    float y;  //y坐标
    float z;  //姿态z
    float w;   //姿态w
    string name; //语音识别名字
    string name1; //地点播报名字
    string present; //介绍语
};

struct Point m_point[8] = {
    {1.020, 2.132, 1.000, 1, "上海", "上上海馆", " 上上海是中国的经济中心"},
    {1.050, 1.171, 1.000, 1, "深圳", "深深圳馆", " 深深圳是中国的科创中心"},
    {2.523, 2.132, 1.000, 1, "吉林", "吉吉林馆", " 吉吉林位于我国东北是人参之都"},
    {2.521, 1.126, 1.000, 1, "广州", "广广州馆", " 广广州自古都是我国的商业之都"},
    {2.558, 0.079, 1.000, 1, "北京", "北北京馆", " 北北京是中国的首都，政治中心"},
    {0.000, -0.059, 0.000, 1.000, "起点", "起点", " 起始点"},
    {0.400, 2.000, -0.707, 0.707, "充电桩", "充电桩", "到达充电桩"},  // 充电桩位置
    {-0.060, -0.059, 0.000, 1.000, "返回点", "返回点", " 返回起点"}
};

struct Point0 {
    float x;  //x坐标
    float y;  //y坐标
    float z;  //姿态z
    float w;   //姿态w
};  

typedef actionlib::SimpleActionClient<move_base_msgs::MoveBaseAction> AC;

class interaction {
public:
    interaction();
    string voice_collect(); //语音采集
    string voice_dictation(const char* filename); //语音听写
    string voice_tts(const char* text); //语音合成
    void goto_nav0(struct Point0* point0);
    void goto_nav(struct Point* point); //导航到目标位置
    void position_correction(struct Point* target_point);
    void precise_nav(struct Point* point);
    void orientation_correction(struct Point* target_point);
    void optimize_nav_params(bool is_precise_mode);
    void zone_navigation(struct Point* point, float precision_radius);
    bool isCloseToTarget(struct Point* point, double threshold = 0.3); //检查是否接近目标点
    void clearCostmaps(); //清除代价地图
    bool performCharging(); //执行充电流程
    bool waitForRelativeMove(ros::ServiceClient& client, relative_move::SetRelativeMove& srv); //等待相对移动完成
    bool attemptARTracking(int max_retries = 3); //AR跟踪重试机制

private:
    ros::NodeHandle n;
    actionlib::SimpleActionClient<move_base_msgs::MoveBaseAction>* ac;
    ros::ServiceClient collect_client, dictation_client, tts_client;
    ros::ServiceClient clear_costmaps_client; //清除代价地图客户端
    ros::ServiceClient relative_move_client; //相对移动客户端
    ros::ServiceClient ar_track_client; //AR码跟踪客户端
    tf::TransformListener tf_listener; //TF监听器
    ros::Publisher clear_costmaps_pub; //发布清除代价地图命令
};

interaction::interaction() {
    collect_client = n.serviceClient<robot_audio::Collect>("voice_collect");
    dictation_client = n.serviceClient<robot_audio::robot_iat>("voice_iat");
    tts_client = n.serviceClient<robot_audio::robot_tts>("voice_tts");
    clear_costmaps_client = n.serviceClient<std_srvs::Empty>("move_base/clear_costmaps");
    clear_costmaps_pub = n.advertise<std_msgs::Empty>("move_base/clear_costmaps", 1);
    
    // 初始化充电相关的服务客户端
    relative_move_client = n.serviceClient<relative_move::SetRelativeMove>("relative_move");
    ar_track_client = n.serviceClient<ar_pose::Track>("track");
}

// ... 保留原有的语音采集、听写、合成函数 ...

bool interaction::isCloseToTarget(struct Point* point, double threshold) {
    try {
        tf::StampedTransform transform;
        tf_listener.lookupTransform("map", "base_link", ros::Time(0), transform);
        
        double current_x = transform.getOrigin().x();
        double current_y = transform.getOrigin().y();
        double distance = sqrt(pow(current_x - point->x, 2) + pow(current_y - point->y, 2));
        
        ROS_INFO("Current position: (%.2f, %.2f), Target: (%.2f, %.2f), Distance: %.2f", 
                 current_x, current_y, point->x, point->y, distance);
        
        return distance < threshold;
    } catch (tf::TransformException ex) {
        ROS_ERROR("Transform error: %s", ex.what());
        return false;
    }
}

void interaction::clearCostmaps() {
    std_srvs::Empty srv;
    if (clear_costmaps_client.call(srv)) {
        ROS_INFO("Costmaps cleared successfully");
    } else {
        ROS_WARN("Failed to clear costmaps");
        // 备用方案：通过topic发布清除命令
        std_msgs::Empty msg;
        clear_costmaps_pub.publish(msg);
    }
    ros::Duration(0.5).sleep(); // 等待清除完成
}

bool interaction::waitForRelativeMove(ros::ServiceClient& client, relative_move::SetRelativeMove& srv) {
    if (!client.call(srv)) {
        ROS_ERROR("Failed to call relative move service");
        return false;
    }
    
    if (!srv.response.success) {
        ROS_ERROR("Relative move service returned failure: %s", srv.response.message.c_str());
        return false;
    }
    
    ros::Duration(1.5).sleep();
    ROS_INFO("Relative move completed successfully");
    return true;
}

bool interaction::attemptARTracking(int max_retries) {
    int retry_count = 0;
    
    while (retry_count < max_retries) {
        ROS_INFO("AR tracking attempt %d/%d", retry_count + 1, max_retries);
        
        ar_pose::Track Track_data;
        Track_data.request.ar_id = 0;
        Track_data.request.goal_dist = 0.3;
        
        if (!ar_track_client.call(Track_data)) {
            ROS_ERROR("Failed to call AR tracking service on attempt %d", retry_count + 1);
            retry_count++;
            
            if (retry_count < max_retries) {
                ROS_WARN("Retrying AR tracking in 1 second...");
                voice_tts("AR跟踪失败，重试中");
                ros::Duration(1.0).sleep();
                
                if (retry_count > 1) {
                    relative_move::SetRelativeMove adjust_move;
                    adjust_move.request.goal.x = 0.1;
                    adjust_move.request.global_frame = "odom";
                    waitForRelativeMove(relative_move_client, adjust_move);
                }
            }
            continue;
        }
        
        if (!Track_data.response.success) {
            ROS_ERROR("AR tracking failed on attempt %d: %s", retry_count + 1, Track_data.response.message.c_str());
            retry_count++;
            
            if (retry_count < max_retries) {
                ROS_WARN("AR tracking unsuccessful, retrying...");
                voice_tts("未找到充电桩AR码，重试中");
                ros::Duration(1.0).sleep();
                
                relative_move::SetRelativeMove adjust_move;
                adjust_move.request.goal.theta = 0.2;
                adjust_move.request.global_frame = "odom";
                waitForRelativeMove(relative_move_client, adjust_move);
            }
            continue;
        }
        
        ROS_INFO("AR tracking successful on attempt %d!", retry_count + 1);
        voice_tts("找到充电桩，正在靠近");
        return true;
    }
    
    ROS_ERROR("AR tracking failed after %d attempts", max_retries);
    voice_tts("多次尝试后仍未找到充电桩AR码");
    return false;
}

bool interaction::performCharging() {
    ROS_INFO("Starting charging process...");
    voice_tts("正在前往充电桩");
    goto_nav(&m_point[6]); // 导航到充电桩
    
    ros::service::waitForService("relative_move");
    ros::service::waitForService("track");
    
    if (!attemptARTracking(3)) {
        ROS_ERROR("Failed to locate charging station after multiple attempts");
        return false;
    }
    
    relative_move::SetRelativeMove RelativeMove_data;
    RelativeMove_data.request.goal.x = -0.09;
    RelativeMove_data.request.global_frame = "odom";
    
    if (!waitForRelativeMove(relative_move_client, RelativeMove_data)) {
        ROS_ERROR("Failed to approach charging station");
        voice_tts("靠近充电桩失败");
        return false;
    }
    
    voice_tts("充电成功");
    ros::Duration(1.0).sleep();
    
    ROS_INFO("Disconnecting from charging station...");
    RelativeMove_data.request.goal.x = 0.15;
    RelativeMove_data.request.global_frame = "odom";
    
    if (!waitForRelativeMove(relative_move_client, RelativeMove_data)) {
        ROS_WARN("Failed to disconnect from charging station properly");
    }
    
    return true;
}

// ... 保留原有的导航、校正、参数优化等函数 ...

int main(int argc, char **argv) {
    ros::init(argc, argv, "interaction");
    interaction audio;
    string dir, text, path;
    ros::Rate rate(10); // 添加循环频率控制
    
    while(ros::ok()) {
        try {
            dir = audio.voice_collect();
            text = audio.voice_dictation(dir.c_str()).c_str();
            ROS_INFO("识别到语音命令: %s", text.c_str());
            
            if(text.find("带我参观一圈") != string::npos || text.find("参观一圈") != string::npos) {
                audio.voice_tts("  好的，这就带您参观");
                for(int i = 0; i < 6; i++) {
                    audio.goto_nav(&m_point[i]);
                    audio.voice_tts(m_point[i].present.c_str());
                }
            }
            else if(text.find("我要到") != string::npos) {
                bool found_location = false;
                for(int i = 0; i <= 6; i++) {
                    if(text.find(m_point[i].name.c_str()) != string::npos) {
                        found_location = true;
                        audio.voice_tts("好的，这就带你去");
                        audio.voice_tts(m_point[i].name1.c_str());
                        
                        ros::Time nav_start = ros::Time::now();
                        audio.zone_navigation(&m_point[i], 0.5);
                        
                        if((ros::Time::now() - nav_start).toSec() > 120.0) {
                            ROS_WARN("导航耗时过长，可能存在问题");
                        }
                        
                        audio.voice_tts(m_point[i].present.c_str());
                        
                        // 使用新的充电服务
                        if (i != 6) { // 如果不是充电桩本身
                            ROS_INFO("开始执行充电流程");
                            audio.voice_tts("现在开始执行充电流程");
                            
                            if (audio.performCharging()) {
                                audio.voice_tts("充电完成，正在返回起点");
                                audio.zone_navigation(&m_point[7], 0.1);
                                audio.voice_tts(m_point[7].present.c_str());
                            } else {
                                audio.voice_tts("充电流程失败，正在返回起点");
                                audio.goto_nav(&m_point[7]);
                            }
                        }
                        break;
                    }
                }
                if (!found_location) {
                    audio.voice_tts("没有找到您说的地点");
                }
            }
        } catch(const std::exception& e) {
            ROS_ERROR("语音识别失败: %s", e.what());
            audio.voice_tts("语音识别失败，请重新尝试");
        }
        rate.sleep();
    }
    return 0;
}
