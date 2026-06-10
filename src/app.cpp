#include "app.hpp"

#include <algorithm>

#include <array>

#include <cmath>

#include <cstdint>

#include <limits>

#include <random>

#include <stdexcept>

#include <string>

#include <utility>

#include <vector>

#include <CL/cl.h>

#define NUM_ENTITIES    100000

#define GRAVITYCONST    6.67430e-11

#define SCALE_G         1.0e8

#define DT              0.016

#define PARTICLE_RADIUS 8

#define MIN_DIST        20.0

static uint32_t frameBuffer[WIDTH * HEIGHT];

static SDL_Window*   window;

static SDL_Renderer* renderer;

static SDL_Texture*  texture;

static double camera_x = WIDTH / 2.0;

static double camera_y = HEIGHT / 2.0;

static double camera_scale = 1.0;

static bool camera_dragging = false;

static int drag_start_x = 0;

static int drag_start_y = 0;

static double cam_drag_start_x = 0.0;

static double cam_drag_start_y = 0.0;

static const double CAM_SCALE_MIN = 0.2;

static const double CAM_SCALE_MAX = 4.0;

static inline void cl_check(cl_int r, const char* where)

{

    if (r != CL_SUCCESS)

    {

        throw std::runtime_error(std::string("OpenCL error at ") + where + ": " + std::to_string((int)r));

    }

}

struct OpenCLGravityRuntime

{

    cl_platform_id platform = nullptr;

    cl_device_id device = nullptr;

    cl_context context = nullptr;

    cl_command_queue queue = nullptr;

    cl_program program = nullptr;

    cl_kernel kernel = nullptr;

    cl_mem d_px = nullptr;

    cl_mem d_py = nullptr;

    cl_mem d_mass = nullptr;

    cl_mem d_ax = nullptr;

    cl_mem d_ay = nullptr;

    int capacity = 0;

    std::vector<float> h_px;

    std::vector<float> h_py;

    std::vector<float> h_mass;

    std::vector<float> h_ax;

    std::vector<float> h_ay;

    void init(int max_particles)

    {

        capacity = max_particles;

        h_px.resize((size_t)capacity);

        h_py.resize((size_t)capacity);

        h_mass.resize((size_t)capacity);

        h_ax.resize((size_t)capacity);

        h_ay.resize((size_t)capacity);

        cl_int err = CL_SUCCESS;

        cl_uint platform_count = 0;

        cl_check(clGetPlatformIDs(0, nullptr, &platform_count), "clGetPlatformIDs(count)");

        if (platform_count == 0)

        {

            throw std::runtime_error("No OpenCL platforms found");

        }

        std::vector<cl_platform_id> platforms(platform_count);

        cl_check(clGetPlatformIDs(platform_count, platforms.data(), nullptr), "clGetPlatformIDs(list)");

        platform = platforms[0];

        err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, nullptr);

        if (err != CL_SUCCESS)

        {

            throw std::runtime_error("No OpenCL GPU device found");

        }

        context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);

        cl_check(err, "clCreateContext");

        queue = clCreateCommandQueue(context, device, 0, &err);

        cl_check(err, "clCreateCommandQueue");

        const char* kernel_src = R"(

__kernel void gravity_tiled(__global const float* px,

                            __global const float* py,

                            __global const float* mass,

                            __global float* ax,

                            __global float* ay,

                            const int n,

                            const float min_dist_sq,

                            const float gravity_k)

{

    const int i = get_global_id(0);

    if (i >= n) return;

    const float xi = px[i];

    const float yi = py[i];

    float axi = 0.0f;

    float ayi = 0.0f;

    __local float s_px[256];

    __local float s_py[256];

    __local float s_m[256];

    const int lid = get_local_id(0);

    for (int tile = 0; tile < n; tile += 256)

    {

        const int j = tile + lid;

        if (j < n)

        {

            s_px[lid] = px[j];

            s_py[lid] = py[j];

            s_m[lid] = mass[j];

        }

        else

        {

            s_px[lid] = 0.0f;

            s_py[lid] = 0.0f;

            s_m[lid] = 0.0f;

        }

        barrier(CLK_LOCAL_MEM_FENCE);

        const int count = (n - tile) > 256 ? 256 : (n - tile);

        for (int tj = 0; tj < count; ++tj)

        {

            const int idx = tile + tj;

            if (idx == i) continue;

            const float dx = s_px[tj] - xi;

            const float dy = s_py[tj] - yi;

            float dist_sq = dx * dx + dy * dy;

            dist_sq = fmaxf(dist_sq, min_dist_sq);

            const float inv_dist = rsqrtf(dist_sq);

            const float inv_dist3 = inv_dist * inv_dist * inv_dist;

            const float scale = gravity_k * s_m[tj] * inv_dist3;

            axi += scale * dx;

            ayi += scale * dy;

        }

        barrier(CLK_LOCAL_MEM_FENCE);

    }

    ax[i] = axi;

    ay[i] = ayi;

}

)";

        size_t src_len = std::strlen(kernel_src);

        program = clCreateProgramWithSource(context, 1, &kernel_src, &src_len, &err);

        cl_check(err, "clCreateProgramWithSource");

        const char* build_opts = "-cl-fast-relaxed-math -cl-mad-enable";

        err = clBuildProgram(program, 1, &device, build_opts, nullptr, nullptr);

        if (err != CL_SUCCESS)

        {

            size_t log_size = 0;

            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);

            std::string log(log_size, '\0');

            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log_size, log.data(), nullptr);

            throw std::runtime_error(std::string("OpenCL build failed:\n") + log);

        }

        kernel = clCreateKernel(program, "gravity_tiled", &err);

        cl_check(err, "clCreateKernel");

        const size_t bytes = (size_t)capacity * sizeof(float);

        d_px = clCreateBuffer(context, CL_MEM_READ_ONLY, bytes, nullptr, &err);

        cl_check(err, "clCreateBuffer(d_px)");

        d_py = clCreateBuffer(context, CL_MEM_READ_ONLY, bytes, nullptr, &err);

        cl_check(err, "clCreateBuffer(d_py)");

        d_mass = clCreateBuffer(context, CL_MEM_READ_ONLY, bytes, nullptr, &err);

        cl_check(err, "clCreateBuffer(d_mass)");

        d_ax = clCreateBuffer(context, CL_MEM_WRITE_ONLY, bytes, nullptr, &err);

        cl_check(err, "clCreateBuffer(d_ax)");

        d_ay = clCreateBuffer(context, CL_MEM_WRITE_ONLY, bytes, nullptr, &err);

        cl_check(err, "clCreateBuffer(d_ay)");

    }

    void run(const std::vector<double>& px,

             const std::vector<double>& py,

             const std::vector<double>& mass,

             std::vector<double>& ax,

             std::vector<double>& ay,

             float min_dist_sq,

             float gravity_k)

    {

        const int n = (int)px.size();

        if (n <= 0) return;

        for (int i = 0; i < n; ++i)

        {

            h_px[i] = (float)px[(size_t)i];

            h_py[i] = (float)py[(size_t)i];

            h_mass[i] = (float)mass[(size_t)i];

        }

        cl_int err = CL_SUCCESS;

        const size_t bytes = (size_t)n * sizeof(float);

        cl_check(clEnqueueWriteBuffer(queue, d_px, CL_TRUE, 0, bytes, h_px.data(), 0, nullptr, nullptr), "clEnqueueWriteBuffer(d_px)");

        cl_check(clEnqueueWriteBuffer(queue, d_py, CL_TRUE, 0, bytes, h_py.data(), 0, nullptr, nullptr), "clEnqueueWriteBuffer(d_py)");

        cl_check(clEnqueueWriteBuffer(queue, d_mass, CL_TRUE, 0, bytes, h_mass.data(), 0, nullptr, nullptr), "clEnqueueWriteBuffer(d_mass)");

        cl_check(clSetKernelArg(kernel, 0, sizeof(cl_mem), &d_px), "clSetKernelArg(0)");

        cl_check(clSetKernelArg(kernel, 1, sizeof(cl_mem), &d_py), "clSetKernelArg(1)");

        cl_check(clSetKernelArg(kernel, 2, sizeof(cl_mem), &d_mass), "clSetKernelArg(2)");

        cl_check(clSetKernelArg(kernel, 3, sizeof(cl_mem), &d_ax), "clSetKernelArg(3)");

        cl_check(clSetKernelArg(kernel, 4, sizeof(cl_mem), &d_ay), "clSetKernelArg(4)");

        cl_check(clSetKernelArg(kernel, 5, sizeof(int), &n), "clSetKernelArg(5)");

        cl_check(clSetKernelArg(kernel, 6, sizeof(float), &min_dist_sq), "clSetKernelArg(6)");

        cl_check(clSetKernelArg(kernel, 7, sizeof(float), &gravity_k), "clSetKernelArg(7)");

        const size_t local_ws = 256;

        const size_t global_ws = ((size_t)n + local_ws - 1) / local_ws * local_ws;

        cl_check(clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &global_ws, &local_ws, 0, nullptr, nullptr), "clEnqueueNDRangeKernel");

        cl_check(clFinish(queue), "clFinish");

        cl_check(clEnqueueReadBuffer(queue, d_ax, CL_TRUE, 0, bytes, h_ax.data(), 0, nullptr, nullptr), "clEnqueueReadBuffer(d_ax)");

        cl_check(clEnqueueReadBuffer(queue, d_ay, CL_TRUE, 0, bytes, h_ay.data(), 0, nullptr, nullptr), "clEnqueueReadBuffer(d_ay)");

        for (int i = 0; i < n; ++i)

        {

            ax[(size_t)i] = (double)h_ax[(size_t)i];

            ay[(size_t)i] = (double)h_ay[(size_t)i];

        }

    }

    ~OpenCLGravityRuntime()

    {

        if (d_px) clReleaseMemObject(d_px);

        if (d_py) clReleaseMemObject(d_py);

        if (d_mass) clReleaseMemObject(d_mass);

        if (d_ax) clReleaseMemObject(d_ax);

        if (d_ay) clReleaseMemObject(d_ay);

        if (kernel) clReleaseKernel(kernel);

        if (program) clReleaseProgram(program);

        if (queue) clReleaseCommandQueue(queue);

        if (context) clReleaseContext(context);

    }

};

static void fb_clear()

{

    memset(frameBuffer, 0, sizeof(frameBuffer));

}

static inline void world_to_screen(double wx, double wy, int &sx, int &sy)

{

    sx = (int)((wx - camera_x) * camera_scale + WIDTH / 2.0);

    sy = (int)((wy - camera_y) * camera_scale + HEIGHT / 2.0);

}

static inline void screen_to_world(int sx, int sy, double &wx, double &wy)

{

    wx = (sx - WIDTH / 2.0) / camera_scale + camera_x;

    wy = (sy - HEIGHT / 2.0) / camera_scale + camera_y;

}

static void fb_draw_circle(int cx, int cy, int r, uint32_t color)

{

    for (int dy = -r; dy <= r; dy++)

    {

        for (int dx = -r; dx <= r; dx++)

        {

            if (dx*dx + dy*dy <= r*r)

            {

                int px = cx + dx;

                int py = cy + dy;

                if (px >= 0 && px < (int)WIDTH && py >= 0 && py < (int)HEIGHT)

                    frameBuffer[py * WIDTH + px] = color;

            }

        }

    }

}

static void fb_draw_rect(int x0, int y0, int x1, int y1, uint32_t color)

{

    if (x0 > x1) std::swap(x0, x1);

    if (y0 > y1) std::swap(y0, y1);

    for (int x = x0; x <= x1; ++x)

    {

        if (x >= 0 && x < (int)WIDTH)

        {

            if (y0 >= 0 && y0 < (int)HEIGHT)

                frameBuffer[y0 * WIDTH + x] = color;

            if (y1 >= 0 && y1 < (int)HEIGHT)

                frameBuffer[y1 * WIDTH + x] = color;

        }

    }

    for (int y = y0; y <= y1; ++y)

    {

        if (y >= 0 && y < (int)HEIGHT)

        {

            if (x0 >= 0 && x0 < (int)WIDTH)

                frameBuffer[y * WIDTH + x0] = color;

            if (x1 >= 0 && x1 < (int)WIDTH)

                frameBuffer[y * WIDTH + x1] = color;

        }

    }

}

static void fb_present()

{

    SDL_UpdateTexture(texture, NULL, frameBuffer, WIDTH * sizeof(uint32_t));

    SDL_RenderClear(renderer);

    SDL_RenderCopy(renderer, texture, NULL, NULL);

    SDL_RenderPresent(renderer);

}

 

struct Particle

{

    double px, py; /*position(pixels, floating point)*/

    double vx, vy; /*velocity(pixels/s)*/

    double mass; /*kg(scaled)*/

    uint32_t color;

    bool active; /*bool to indicate if the particle is used*/

    Particle() : px(0), py(0), vx(0), vy(0), mass(0), color(0xFFFFFFFF), active(false) {}

};

struct Metrics

{

    int frame = 0;

    int active_particles = 0;

    long long gravity_pairs = 0;

    double acceleration_ms = 0.0;

    double collision_ms = 0.0;

    double update_ms = 0.0;

    double render_ms = 0.0;

    double frame_ms = 0.0;

};

class Simulator

{

    Particle particles[NUM_ENTITIES];

    int count;

    bool collision_bounds = false;

    double bound_min_x = 0.0;

    double bound_max_x = 0.0;

    double bound_min_y = 0.0;

    double bound_max_y = 0.0;

    std::vector<double> active_px;

    std::vector<double> active_py;

    std::vector<double> active_mass;

    std::vector<double> active_vx;

    std::vector<double> active_vy;

    std::vector<double> active_inv_mass;

    std::vector<double> ax_active;

    std::vector<double> ay_active;

    std::vector<double> collision_dpx;

    std::vector<double> collision_dpy;

    std::vector<double> collision_dvx;

    std::vector<double> collision_dvy;

    std::vector<int> active_indices;

    std::vector<std::pair<long long, int>> collision_entries;

    std::vector<long long> collision_cell_keys;

    std::vector<size_t> collision_cell_offsets;

    OpenCLGravityRuntime cl_gravity;

public:

    Simulator() : count(0)

    {

        memset(particles, 0, sizeof(particles));

        active_px.reserve(NUM_ENTITIES);

        active_py.reserve(NUM_ENTITIES);

        active_mass.reserve(NUM_ENTITIES);

        active_vx.reserve(NUM_ENTITIES);

        active_vy.reserve(NUM_ENTITIES);

        active_inv_mass.reserve(NUM_ENTITIES);

        ax_active.reserve(NUM_ENTITIES);

        ay_active.reserve(NUM_ENTITIES);

        collision_dpx.reserve(NUM_ENTITIES);

        collision_dpy.reserve(NUM_ENTITIES);

        collision_dvx.reserve(NUM_ENTITIES);

        collision_dvy.reserve(NUM_ENTITIES);

        active_indices.reserve(NUM_ENTITIES);

        collision_entries.reserve(NUM_ENTITIES);

        collision_cell_keys.reserve(NUM_ENTITIES);

        collision_cell_offsets.reserve(NUM_ENTITIES + 1);

        cl_gravity.init(NUM_ENTITIES);

    }

    /*add a particle at screen position (x,y) with given mass and initial velocity*/

    void add_particle(double x, double y,

                      double vx, double vy,

                      double mass, uint32_t color)

    {

        if (count >= NUM_ENTITIES) return;

        Particle& p = particles[count++];

        p.px = x;

        p.py = y;

        p.vx = vx;

        p.vy = vy;

        p.mass = mass;

        p.color = color;

        p.active = true;

    }

    /*one physics step */

    long long update(double &accel_ms, double &collision_ms, long long &collision_count)

    {

        collision_count = 0;

        /*accumulate gravitational accelerations */

        auto accel_start = std::chrono::steady_clock::now();

        active_px.clear();

        active_py.clear();

        active_mass.clear();

        active_vx.clear();

        active_vy.clear();

        active_inv_mass.clear();

        active_indices.clear();

        for (int i = 0; i < count; ++i)

        {

            if (particles[i].active)

            {

                active_indices.push_back(i);

                active_px.push_back(particles[i].px);

                active_py.push_back(particles[i].py);

                active_mass.push_back(particles[i].mass);

                active_vx.push_back(particles[i].vx);

                active_vy.push_back(particles[i].vy);

                active_inv_mass.push_back(1.0 / particles[i].mass);

            }

        }

        int active_count = (int)active_indices.size();

        ax_active.assign(active_count, 0.0);

        ay_active.assign(active_count, 0.0);

        const double min_dist_sq = MIN_DIST * MIN_DIST;

        const double gravity_k = SCALE_G * GRAVITYCONST;

        long long pair_count = (long long)active_count * (active_count - 1) / 2;

        if (active_count > 0)

        {

            cl_gravity.run(active_px,

                           active_py,

                           active_mass,

                           ax_active,

                           ay_active,

                           (float)min_dist_sq,

                           (float)gravity_k);

        }

 

 

        auto accel_end = std::chrono::steady_clock::now();

        accel_ms = std::chrono::duration<double, std::milli>(accel_end - accel_start).count();

        for (int ai = 0; ai < active_count; ++ai)

        {

            const int i = active_indices[ai];

            Particle& p = particles[i];

            p.vx += ax_active[ai] * DT;

            p.vy += ay_active[ai] * DT;

            p.px += p.vx * DT;

            p.py += p.vy * DT;

            if (collision_bounds)

            {

                if (p.px - PARTICLE_RADIUS < bound_min_x)

                {

                    p.px = bound_min_x + PARTICLE_RADIUS;

                    p.vx = fabs(p.vx);

                }

                else if (p.px + PARTICLE_RADIUS > bound_max_x)

                {

                    p.px = bound_max_x - PARTICLE_RADIUS;

                    p.vx = -fabs(p.vx);

                }

                if (p.py - PARTICLE_RADIUS < bound_min_y)

                {

                    p.py = bound_min_y + PARTICLE_RADIUS;

                    p.vy = fabs(p.vy);

                }

                else if (p.py + PARTICLE_RADIUS > bound_max_y)

                {

                    p.py = bound_max_y - PARTICLE_RADIUS;

                    p.vy = -fabs(p.vy);

                }

            }

        }

        auto collision_start = std::chrono::steady_clock::now();

        /*Spatial hash broad-phase + elastic narrow-phase response */

        const double min_coll_dist = 2.0 * PARTICLE_RADIUS;

        const double min_coll_dist_sq = min_coll_dist * min_coll_dist;

        const double cell_size = min_coll_dist;

        auto to_cell = [&](double v) {

            return (int)std::floor(v / cell_size);

        };

        auto cell_key = [&](int cx, int cy) {

            return (static_cast<long long>(cx) << 32) | (static_cast<unsigned int>(cy));

        };

        collision_entries.clear();

        collision_entries.reserve(std::max(collision_entries.capacity(), (size_t)active_count));

        for (int ai = 0; ai < active_count; ++ai)

        {

            int i = active_indices[ai];

            const Particle& p = particles[i];

            active_px[ai] = p.px;

            active_py[ai] = p.py;

            active_vx[ai] = p.vx;

            active_vy[ai] = p.vy;

            int cx = to_cell(p.px);

            int cy = to_cell(p.py);

            collision_entries.push_back({cell_key(cx, cy), ai});

        }

        std::sort(collision_entries.begin(), collision_entries.end(),

                  [](const std::pair<long long, int>& a, const std::pair<long long, int>& b) {

                      return a.first < b.first;

                  });

        collision_cell_keys.clear();

        collision_cell_offsets.clear();

        collision_cell_keys.reserve(collision_entries.size());

        collision_cell_offsets.reserve(collision_entries.size() + 1);

        for (size_t i = 0; i < collision_entries.size(); ++i)

        {

            if (i == 0 || collision_entries[i].first != collision_entries[i - 1].first)

            {

                collision_cell_keys.push_back(collision_entries[i].first);

                collision_cell_offsets.push_back(i);

            }

        }

        collision_cell_offsets.push_back(collision_entries.size());

        collision_dpx.assign(active_count, 0.0);

        collision_dpy.assign(active_count, 0.0);

        collision_dvx.assign(active_count, 0.0);

        collision_dvy.assign(active_count, 0.0);

        auto resolve_collision_pair = [&](int ai, int aj) {

            double dx = active_px[aj] - active_px[ai];

            double dy = active_py[aj] - active_py[ai];

            double dist_sq = dx * dx + dy * dy;

            if (dist_sq <= 0.0 || dist_sq > min_coll_dist_sq) return;

            double dist = std::sqrt(dist_sq);

            collision_count++;

            double inv_dist = 1.0 / dist;

            double nx = dx * inv_dist;

            double ny = dy * inv_dist;

            double overlap = 0.5 * (min_coll_dist - dist);

            collision_dpx[ai] -= nx * overlap;

            collision_dpy[ai] -= ny * overlap;

            collision_dpx[aj] += nx * overlap;

            collision_dpy[aj] += ny * overlap;

            double rvx = active_vx[aj] - active_vx[ai];

            double rvy = active_vy[aj] - active_vy[ai];

            double vel_along_normal = rvx * nx + rvy * ny;

            if (vel_along_normal >= 0.0) return;

            double restitution = 1.0;

            double inv_mass_a = active_inv_mass[ai];

            double inv_mass_b = active_inv_mass[aj];

            double impulse_mag = -(1.0 + restitution) * vel_along_normal / (inv_mass_a + inv_mass_b);

            double impulse_x = impulse_mag * nx;

            double impulse_y = impulse_mag * ny;

            collision_dvx[ai] -= impulse_x * inv_mass_a;

            collision_dvy[ai] -= impulse_y * inv_mass_a;

            collision_dvx[aj] += impulse_x * inv_mass_b;

            collision_dvy[aj] += impulse_y * inv_mass_b;

        };

        const int neighbor_offsets[4][2] = {

            {1, 0},

            {0, 1},

            {1, 1},

            {-1, 1}

        };

        auto find_cell_index = [&](long long key) -> int {

            auto it = std::lower_bound(collision_cell_keys.begin(), collision_cell_keys.end(), key);

            if (it == collision_cell_keys.end() || *it != key) return -1;

            return (int)std::distance(collision_cell_keys.begin(), it);

        };

        for (size_t cell_idx = 0; cell_idx < collision_cell_keys.size(); ++cell_idx)

        {

            long long key = collision_cell_keys[cell_idx];

            int cx = static_cast<int>(key >> 32);

            int cy = static_cast<int>(static_cast<uint32_t>(key & 0xFFFFFFFFULL));

            size_t begin = collision_cell_offsets[cell_idx];

            size_t end = collision_cell_offsets[cell_idx + 1];

            for (size_t a = begin; a < end; ++a)

            {

                const int ai = collision_entries[a].second;

                for (size_t b = a + 1; b < end; ++b)

                {

                    resolve_collision_pair(ai, collision_entries[b].second);

                }

            }

            for (int n = 0; n < 4; ++n)

            {

                int ncx = cx + neighbor_offsets[n][0];

                int ncy = cy + neighbor_offsets[n][1];

                int neighbor_idx = find_cell_index(cell_key(ncx, ncy));

                if (neighbor_idx < 0) continue;

                size_t other_begin = collision_cell_offsets[(size_t)neighbor_idx];

                size_t other_end = collision_cell_offsets[(size_t)neighbor_idx + 1];

                for (size_t a = begin; a < end; ++a)

                {

                    const int ai = collision_entries[a].second;

                    for (size_t b = other_begin; b < other_end; ++b)

                    {

                        resolve_collision_pair(ai, collision_entries[b].second);

                    }

                }

            }

        }

        for (int ai = 0; ai < active_count; ++ai)

        {

            const int i = active_indices[ai];

            Particle& p = particles[i];

            p.px = active_px[ai] + collision_dpx[ai];

            p.py = active_py[ai] + collision_dpy[ai];

            p.vx = active_vx[ai] + collision_dvx[ai];

            p.vy = active_vy[ai] + collision_dvy[ai];

        }

        auto collision_end = std::chrono::steady_clock::now();

        collision_ms = std::chrono::duration<double, std::milli>(collision_end - collision_start).count();

        return pair_count;

    }

    /*render all active particles */

    void render()

    {

        fb_clear();

        for (int i = 0; i < count; i++)

        {

            if (!particles[i].active) continue;

            int sx, sy;

            world_to_screen(particles[i].px, particles[i].py, sx, sy);

            int radius = (int)fmax(1.0, PARTICLE_RADIUS * camera_scale);

            fb_draw_circle(sx, sy, radius, particles[i].color);

        }

        if (collision_bounds)

        {

            int x0, y0, x1, y1;

            world_to_screen(bound_min_x, bound_min_y, x0, y1);

            world_to_screen(bound_max_x, bound_max_y, x1, y0);

            fb_draw_rect(x0, y0, x1, y1, 0xFFFFFFFF);

        }

        fb_present();

    }

    int get_count() const

    {

        return count;

    }

    void enable_collision_bounds(double square_size)

    {

        collision_bounds = true;

        bound_min_x = WIDTH / 2.0 - square_size * 0.5;

        bound_max_x = WIDTH / 2.0 + square_size * 0.5;

        bound_min_y = HEIGHT / 2.0 - square_size * 0.5;

        bound_max_y = HEIGHT / 2.0 + square_size * 0.5;

    }

    void disable_collision_bounds()

    {

        collision_bounds = false;

    }

};

static void setup_solar_system(Simulator &sim)

{

    const double sun_mass = 4.0e8;

    sim.add_particle(WIDTH/2, HEIGHT/2,

                     0, 0,

                     sun_mass, 0xFFFFFF88);   /*Sun*/

    auto orbit_v = [&](double radius) {

        return sqrt(SCALE_G * GRAVITYCONST * sun_mass / radius);

    };

    /*Mercury*/

    sim.add_particle(WIDTH/2 + 100, HEIGHT/2,

                     0, orbit_v(100),

                     5.5e3, 0xFFAAAAAA);

    /*Venus*/

    sim.add_particle(WIDTH/2 + 150, HEIGHT/2,

                     0, orbit_v(150),

                     8.15e4, 0xFFCCAA77);

    /*Earth*/

    sim.add_particle(WIDTH/2 + 200, HEIGHT/2,

                     0, orbit_v(200),

                     1.0e5, 0xFF4488FF);

    /*Mars*/

    sim.add_particle(WIDTH/2 + 250, HEIGHT/2,

                     0, orbit_v(250),

                     1.07e4, 0xFFFF5544);

    /*Jupiter*/

    sim.add_particle(WIDTH/2 + 320, HEIGHT/2,

                     0, orbit_v(320),

                     3.18e7, 0xFFFFCC88);

    /*Saturn*/

    sim.add_particle(WIDTH/2 + 400, HEIGHT/2,

                     0, orbit_v(400),

                     9.52e6, 0xFFDDDD99);

    /*Uranus*/

    sim.add_particle(WIDTH/2 + 480, HEIGHT/2,

                     0, orbit_v(480),

                     1.45e6, 0xFF88CCFF);

    /*Neptune*/

    sim.add_particle(WIDTH/2 + 560, HEIGHT/2,

                     0, orbit_v(560),

                     1.71e6, 0xFF4466FF);

}

static void simulate_collision(Simulator &sim, int num_bodies = 10, double square_size = 100.0)

{

    sim.enable_collision_bounds(square_size);

    std::mt19937 rng(123456);

    std::uniform_real_distribution<double> pos(-square_size * 0.45, square_size * 0.45);

    std::uniform_real_distribution<double> vel(-100.0, 100.0);

    std::uniform_real_distribution<double> mass(5.0e4, 2.0e5);

    std::uniform_int_distribution<int> color_dist(0, 0xFFFFFF);

    for (int i = 0; i < num_bodies; ++i)

    {

        double x = WIDTH / 2.0 + pos(rng);

        double y = HEIGHT / 2.0 + pos(rng);

        double vx = vel(rng);

        double vy = vel(rng);

        uint32_t color = 0xFF000000 | (uint32_t)color_dist(rng);

        sim.add_particle(x, y, vx, vy, mass(rng), color);

    }

}

static void simulate_space(Simulator &sim)

{

    setup_solar_system(sim);

}

static void init_graphics()

{

    SDL_Init(SDL_INIT_VIDEO);

    memset(frameBuffer, 0, sizeof(frameBuffer));

    window = SDL_CreateWindow("Gravity Simulator",

        SDL_WINDOWPOS_CENTERED,

        SDL_WINDOWPOS_CENTERED,

        WIDTH,

        HEIGHT,

        SDL_WINDOW_SHOWN);

    renderer = SDL_CreateRenderer(window, -1,

        SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC);

    texture = SDL_CreateTexture(renderer,

        SDL_PIXELFORMAT_ARGB8888,

        SDL_TEXTUREACCESS_STREAMING,

        WIDTH,

        HEIGHT);

}

 

void app_loop()

{

    init_graphics();

    static Simulator sim;

 

    int use_collision_mode = 1; // set to true to test the collision scenario

    const int collision_bodies = 2048;

    const double collision_square = 100.0;

    std::cout<<"Selecting simulation mode: 0 = Solar System, 1 = Collision Test\n";

    //std::cin>>use_collision_mode;

    if (use_collision_mode == 1)

    {

        simulate_collision(sim, collision_bodies, collision_square);

    }

    else

    {

        simulate_space(sim);

    }

    bool running = true;

    SDL_Event event;

    Metrics metrics;

    auto second_start = std::chrono::steady_clock::now();

    auto simulation_start = std::chrono::steady_clock::now();

    int second_frames = 0;

    long long second_collision_events = 0;

    double second_accel_ms_total = 0.0;

    double second_collision_ms_total = 0.0;

   

    /* Global statistics */

    long long total_collision_events = 0;

    double total_accel_ms = 0.0;

    double total_collision_ms = 0.0;

    double total_update_ms = 0.0;

    double total_render_ms = 0.0;

    double max_frame_ms = 0.0;

    double min_frame_ms = 1e9;

    while (running)

    {

        while (SDL_PollEvent(&event))

        {

            if (event.type == SDL_QUIT ||

               (event.type == SDL_KEYDOWN &&

                event.key.keysym.sym == SDLK_ESCAPE))

            {

                running = false;

            }

            else if (event.type == SDL_MOUSEWHEEL)

            {

                if (event.wheel.y > 0)

                    camera_scale = fmin(camera_scale * 1.1, CAM_SCALE_MAX);

                else if (event.wheel.y < 0)

                    camera_scale = fmax(camera_scale * 0.9, CAM_SCALE_MIN);

            }

            else if (event.type == SDL_MOUSEBUTTONDOWN)

            {

                if (event.button.button == SDL_BUTTON_RIGHT)

                {

                    camera_dragging = true;

                    drag_start_x = event.button.x;

                    drag_start_y = event.button.y;

                    cam_drag_start_x = camera_x;

                    cam_drag_start_y = camera_y;

                }

            }

            else if (event.type == SDL_MOUSEBUTTONUP)

            {

                if (event.button.button == SDL_BUTTON_RIGHT)

                {

                    camera_dragging = false;

                }

            }

            else if (event.type == SDL_MOUSEMOTION)

            {

                if (camera_dragging)

                {

                    int dx = event.motion.x - drag_start_x;

                    int dy = event.motion.y - drag_start_y;

                    camera_x = cam_drag_start_x - dx / camera_scale;

                    camera_y = cam_drag_start_y - dy / camera_scale;

                }

            }

            else if (event.type == SDL_KEYDOWN)

            {

                const double pan_step = 30.0 / camera_scale;

                if (event.key.keysym.sym == SDLK_LEFT)

                    camera_x -= pan_step;

                else if (event.key.keysym.sym == SDLK_RIGHT)

                    camera_x += pan_step;

                else if (event.key.keysym.sym == SDLK_UP)

                    camera_y -= pan_step;

                else if (event.key.keysym.sym == SDLK_DOWN)

                    camera_y += pan_step;

            }

        }

        auto frame_start = std::chrono::steady_clock::now();

        double accel_ms = 0.0;

        double collision_ms = 0.0;

        long long collision_events = 0;

        auto update_start = std::chrono::steady_clock::now();

        long long pair_count = sim.update(accel_ms, collision_ms, collision_events);

        auto update_end = std::chrono::steady_clock::now();

        auto render_start = std::chrono::steady_clock::now();

        sim.render();

        auto render_end = std::chrono::steady_clock::now();

        auto frame_end = render_end;

        metrics.frame += 1;

        metrics.active_particles = sim.get_count();

        metrics.gravity_pairs = pair_count;

        metrics.acceleration_ms = accel_ms;

        metrics.collision_ms = collision_ms;

        metrics.update_ms = std::chrono::duration<double, std::milli>(update_end - update_start).count();

        metrics.render_ms = std::chrono::duration<double, std::milli>(render_end - render_start).count();

        metrics.frame_ms = std::chrono::duration<double, std::milli>(frame_end - frame_start).count();

        second_frames += 1;

        second_collision_events += collision_events;

        second_accel_ms_total += accel_ms;

        second_collision_ms_total += collision_ms;

       

        /* Accumulate global statistics */

        total_collision_events += collision_events;

        total_accel_ms += accel_ms;

        total_collision_ms += collision_ms;

        total_update_ms += metrics.update_ms;

        total_render_ms += metrics.render_ms;

        max_frame_ms = fmax(max_frame_ms, metrics.frame_ms);

        min_frame_ms = fmin(min_frame_ms, metrics.frame_ms);

        double running_avg_accel_ms = metrics.frame > 0 ? total_accel_ms / metrics.frame : 0.0;

        double running_avg_collision_ms = metrics.frame > 0 ? total_collision_ms / metrics.frame : 0.0;

        std::cout << "Frame " << metrics.frame << "\n"

                  << " active_particles=" << metrics.active_particles << "\n"

                  << " gravity_pairs=" << metrics.gravity_pairs << "\n"

                  << " collision_events=" << collision_events << "\n"

                  << " accel_ms=" << metrics.acceleration_ms << "\n"

                  << " collision_ms=" << metrics.collision_ms << "\n"

                  << " running_avg_accel_ms=" << running_avg_accel_ms << "\n"

                  << " running_avg_collision_ms=" << running_avg_collision_ms << "\n"

                  << " update_ms=" << metrics.update_ms << "\n"

                  << " render_ms=" << metrics.render_ms << "\n"

                  << " frame_ms=" << metrics.frame_ms << "\n\n";

        auto now = std::chrono::steady_clock::now();

        double elapsed_sec = std::chrono::duration<double>(now - second_start).count();

        if (elapsed_sec >= 1.0)

        {

            double avg_accel_ms_sec = second_frames > 0 ? second_accel_ms_total / second_frames : 0.0;

            double avg_collision_ms = second_frames > 0 ? second_collision_ms_total / second_frames : 0.0;

            std::cout << "SECOND SUMMARY\n"

                      << " collision_events_sec=" << second_collision_events << "\n"

                      << " accel_ms_total_sec=" << second_accel_ms_total << "\n"

                      << " avg_accel_ms_sec=" << avg_accel_ms_sec << "\n"

                      << " collision_ms_total_sec=" << second_collision_ms_total << "\n"

                      << " avg_collision_ms=" << avg_collision_ms << "\n\n";

            second_start = now;

            second_frames = 0;

            second_collision_events = 0;

            second_accel_ms_total = 0.0;

            second_collision_ms_total = 0.0;

        }

        std::this_thread::sleep_for(std::chrono::milliseconds(16));

    }

    /* Final summary report */

    auto simulation_end = std::chrono::steady_clock::now();

    double total_simulation_time = std::chrono::duration<double>(simulation_end - simulation_start).count();

    double avg_accel_ms = metrics.frame > 0 ? total_accel_ms / metrics.frame : 0.0;

    double avg_collision_ms_frame = metrics.frame > 0 ? total_collision_ms / metrics.frame : 0.0;

    double avg_update_ms = metrics.frame > 0 ? total_update_ms / metrics.frame : 0.0;

    double avg_render_ms = metrics.frame > 0 ? total_render_ms / metrics.frame : 0.0;

    double avg_frame_ms = metrics.frame > 0 ? (total_update_ms + total_render_ms) / metrics.frame : 0.0;

    std::cout << "\n\n=== FINAL SIMULATION REPORT ===\n"

              << "Total frames: " << metrics.frame << "\n"

              << "Total simulation time: " << total_simulation_time << " seconds\n"

              << "FPS average: " << (metrics.frame / total_simulation_time) << "\n"

              << "\n--- Acceleration/Gravity ---\n"

              << "Total accel_ms: " << total_accel_ms << "\n"

              << "Average accel_ms per frame: " << avg_accel_ms << "\n"

              << "\n--- Collisions ---\n"

              << "Total collision events: " << total_collision_events << "\n"

              << "Collision events per second: " << (total_collision_events / total_simulation_time) << "\n"

              << "Total collision_ms: " << total_collision_ms << "\n"

              << "Average collision_ms per frame: " << avg_collision_ms_frame << "\n"

              << "\n--- Frame Timing ---\n"

              << "Average update_ms: " << avg_update_ms << "\n"

              << "Average render_ms: " << avg_render_ms << "\n"

              << "Average frame_ms: " << avg_frame_ms << "\n"

              << "Max frame_ms: " << max_frame_ms << "\n"

              << "Min frame_ms: " << min_frame_ms << "\n"

              << "=============================\n\n";

    SDL_DestroyTexture(texture);

    SDL_DestroyRenderer(renderer);

    SDL_DestroyWindow(window);

    SDL_Quit();

}