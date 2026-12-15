#include <FML/Global/Global.h>
#include <FML/LuaFileParser/LuaFileParser.h>
#include <iostream>

int main(int argc, char ** argv) {
    if (argc < 2) {
        if (FML::ThisTask == 0)
            std::cout << "Usage: hod parameterfile.lua\n";
        return 1;
    }
    FML::FILEUTILS::LuaFileParser param(argv[1]);
    const double nbar = param.read_double("nbar");
    if (FML::ThisTask == 0)
        std::cout << "nbar = " << nbar << "\n";
    return 0;
}
