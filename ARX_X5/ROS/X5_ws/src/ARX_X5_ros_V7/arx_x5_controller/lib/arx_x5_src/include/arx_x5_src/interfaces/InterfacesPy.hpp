#pragma once

#include "arx_x5_src/interfaces/InterfacesThread.hpp"

namespace arx::x5
{
    class InterfacesPy
    {
    public:
        InterfacesPy(const std::string& urdf_path, const std::string &name, int type);
        ~InterfacesPy();

        bool get_joint_names();
        bool go_home();
        bool gravity_compensation();

        bool set_arm_status(int state);

        bool set_joint_positions(std::vector<double> pos);
        bool set_joint_velocities();
        bool set_ee_pose(std::vector<double> pose);

        bool set_catch(double pos);

        std::vector<double> get_joint_positions();

        std::vector<double> get_joint_velocities();

        std::vector<double> get_joint_currents();

        std::vector<double> get_ee_pose();

        std::vector<double> get_ee_pose_xyzrpy();
        void arx_x(double arx1, double arx2, double arx3);

    private:
        class impl;
        std::unique_ptr<impl> pimpl;
    };
}

namespace arx::solve
{
    Eigen::Isometry3d Xyzrpy2Isometry(double input[6]);
    std::vector<double> Isometry2Xyzrpy(Eigen::Isometry3d pose);
}
