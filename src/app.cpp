#include "app.hpp"

#include <algorithm>

#include <array>

#include <cmath>

#include <random>

#if defined(__SSE2__)

#include <emmintrin.h>

#endif

#define NUM_ENTITIES    100000

#define GRAVITYCONST    6.67430e-11

#define SCALE_G         1.0e8       /* Scale factor to make gravity visible on screen */

#define DT              0.016       /* Delta time per frame (~60fps) */

#define PARTICLE_RADIUS 8           /* Visual radius in pixels */

#define MIN_DIST        20.0        /* Minimum distance to avoid singularity */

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

public:

    Simulator() : count(0)

    {

        memset(particles, 0, sizeof(particles));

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

        std::array<double, NUM_ENTITIES> active_px{};

        std::array<double, NUM_ENTITIES> active_py{};

        std::array<double, NUM_ENTITIES> active_mass{};

        std::array<double, NUM_ENTITIES> ax_active{};

        std::array<double, NUM_ENTITIES> ay_active{};

        std::array<int, NUM_ENTITIES> active_indices{};

        int active_count = 0;

        for (int i = 0; i < count; ++i)

        {

            if (particles[i].active)

            {

                active_indices[active_count] = i;

                active_px[active_count] = particles[i].px;

                active_py[active_count] = particles[i].py;

                active_mass[active_count] = particles[i].mass;

                active_count++;

            }

        }

        const double min_dist_sq = MIN_DIST * MIN_DIST;

        const double gravity_k = SCALE_G * GRAVITYCONST;

        #pragma omp parallel for schedule(static)

        for (int ai = 0; ai < active_count; ++ai)

        {

            const double px_i = active_px[ai];

            const double py_i = active_py[ai];

            double ax_i = 0.0;

            double ay_i = 0.0;

#if defined(__SSE2__)

            const __m128d px_i_v = _mm_set1_pd(px_i);

            const __m128d py_i_v = _mm_set1_pd(py_i);

            const __m128d min_dist_sq_v = _mm_set1_pd(min_dist_sq);

            const __m128d gravity_k_v = _mm_set1_pd(gravity_k);

            const __m128d one_v = _mm_set1_pd(1.0);

            __m128d ax_v = _mm_setzero_pd();

            __m128d ay_v = _mm_setzero_pd();

            int aj = 0;

            for (; aj + 1 < ai; aj += 2)

            {

                const __m128d px_j = _mm_loadu_pd(&active_px[aj]);

                const __m128d py_j = _mm_loadu_pd(&active_py[aj]);

                const __m128d mass_j = _mm_loadu_pd(&active_mass[aj]);

                const __m128d dx_v = _mm_sub_pd(px_j, px_i_v);

                const __m128d dy_v = _mm_sub_pd(py_j, py_i_v);

                __m128d dist_sq_v = _mm_add_pd(_mm_mul_pd(dx_v, dx_v), _mm_mul_pd(dy_v, dy_v));

                dist_sq_v = _mm_max_pd(dist_sq_v, min_dist_sq_v);

                const __m128d inv_dist_v = _mm_div_pd(one_v, _mm_sqrt_pd(dist_sq_v));

                const __m128d inv_dist3_v = _mm_mul_pd(_mm_mul_pd(inv_dist_v, inv_dist_v), inv_dist_v);

                const __m128d scale_v = _mm_mul_pd(_mm_mul_pd(gravity_k_v, mass_j), inv_dist3_v);

                ax_v = _mm_add_pd(ax_v, _mm_mul_pd(scale_v, dx_v));

                ay_v = _mm_add_pd(ay_v, _mm_mul_pd(scale_v, dy_v));

            }

            alignas(16) double ax_lanes[2];

            alignas(16) double ay_lanes[2];

            _mm_store_pd(ax_lanes, ax_v);

            _mm_store_pd(ay_lanes, ay_v);

            ax_i += ax_lanes[0] + ax_lanes[1];

            ay_i += ay_lanes[0] + ay_lanes[1];

            for (; aj < ai; ++aj)

            {

                const double dx = active_px[aj] - px_i;

                const double dy = active_py[aj] - py_i;

                const double dist_sq = std::max(dx * dx + dy * dy, min_dist_sq);

                const double inv_dist = 1.0 / std::sqrt(dist_sq);

                const double inv_dist3 = inv_dist * inv_dist * inv_dist;

                const double scale = gravity_k * active_mass[aj] * inv_dist3;

                ax_i += scale * dx;

                ay_i += scale * dy;

            }

            ax_v = _mm_setzero_pd();

            ay_v = _mm_setzero_pd();

            aj = ai + 1;

            for (; aj + 1 < active_count; aj += 2)

            {

                const __m128d px_j = _mm_loadu_pd(&active_px[aj]);

                const __m128d py_j = _mm_loadu_pd(&active_py[aj]);

                const __m128d mass_j = _mm_loadu_pd(&active_mass[aj]);

                const __m128d dx_v = _mm_sub_pd(px_j, px_i_v);

                const __m128d dy_v = _mm_sub_pd(py_j, py_i_v);

                __m128d dist_sq_v = _mm_add_pd(_mm_mul_pd(dx_v, dx_v), _mm_mul_pd(dy_v, dy_v));

                dist_sq_v = _mm_max_pd(dist_sq_v, min_dist_sq_v);

                const __m128d inv_dist_v = _mm_div_pd(one_v, _mm_sqrt_pd(dist_sq_v));

                const __m128d inv_dist3_v = _mm_mul_pd(_mm_mul_pd(inv_dist_v, inv_dist_v), inv_dist_v);

                const __m128d scale_v = _mm_mul_pd(_mm_mul_pd(gravity_k_v, mass_j), inv_dist3_v);

                ax_v = _mm_add_pd(ax_v, _mm_mul_pd(scale_v, dx_v));

                ay_v = _mm_add_pd(ay_v, _mm_mul_pd(scale_v, dy_v));

            }

            _mm_store_pd(ax_lanes, ax_v);

            _mm_store_pd(ay_lanes, ay_v);

            ax_i += ax_lanes[0] + ax_lanes[1];

            ay_i += ay_lanes[0] + ay_lanes[1];

            for (; aj < active_count; ++aj)

            {

                const double dx = active_px[aj] - px_i;

                const double dy = active_py[aj] - py_i;

                const double dist_sq = std::max(dx * dx + dy * dy, min_dist_sq);

                const double inv_dist = 1.0 / std::sqrt(dist_sq);

                const double inv_dist3 = inv_dist * inv_dist * inv_dist;

                const double scale = gravity_k * active_mass[aj] * inv_dist3;

                ax_i += scale * dx;

                ay_i += scale * dy;

            }

#else

            #pragma omp simd reduction(+:ax_i, ay_i)

            for (int aj = 0; aj < ai; ++aj)

            {

                const double dx = active_px[aj] - px_i;

                const double dy = active_py[aj] - py_i;

                const double dist_sq = std::max(dx * dx + dy * dy, min_dist_sq);

                const double inv_dist = 1.0 / std::sqrt(dist_sq);

                const double inv_dist3 = inv_dist * inv_dist * inv_dist;

                const double scale = gravity_k * active_mass[aj] * inv_dist3;

                ax_i += scale * dx;

                ay_i += scale * dy;

            }

            #pragma omp simd reduction(+:ax_i, ay_i)

            for (int aj = ai + 1; aj < active_count; ++aj)

            {

                const double dx = active_px[aj] - px_i;

                const double dy = active_py[aj] - py_i;

                const double dist_sq = std::max(dx * dx + dy * dy, min_dist_sq);

                const double inv_dist = 1.0 / std::sqrt(dist_sq);

                const double inv_dist3 = inv_dist * inv_dist * inv_dist;

                const double scale = gravity_k * active_mass[aj] * inv_dist3;

                ax_i += scale * dx;

                ay_i += scale * dy;

            }

#endif

            ax_active[ai] = ax_i;

            ay_active[ai] = ay_i;

        }

        long long pair_count = (long long)active_count * (active_count - 1) / 2;

        auto accel_end = std::chrono::steady_clock::now();

        accel_ms = std::chrono::duration<double, std::milli>(accel_end - accel_start).count();

        #pragma omp parallel for schedule(static)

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

        /*elastic collisions between particles, with angle-aware response */

        const double min_coll_dist = 2.0 * PARTICLE_RADIUS;

        const double min_coll_dist_sq = min_coll_dist * min_coll_dist;

        for (int ai = 0; ai < active_count; ++ai)

        {

            const int i = active_indices[ai];

            for (int aj = ai + 1; aj < active_count; ++aj)

            {

                const int j = active_indices[aj];

                Particle& a = particles[i];

                Particle& b = particles[j];

                double dx = b.px - a.px;

                double dy = b.py - a.py;

                double dist_sq = dx*dx + dy*dy;

                if (dist_sq <= 0.0 || dist_sq > min_coll_dist_sq) continue;

                double dist = sqrt(dist_sq);

                collision_count++;

                double nx = dx / dist;

                double ny = dy / dist;

                double overlap = 0.5 * (min_coll_dist - dist);

                a.px -= nx * overlap;

                a.py -= ny * overlap;

                b.px += nx * overlap;

                b.py += ny * overlap;

                /*relative velocity*/

                double rvx = b.vx - a.vx;

                double rvy = b.vy - a.vy;

                double vel_along_normal = rvx * nx + rvy * ny;

                if (vel_along_normal >= 0.0)

                    continue;

                double restitution = 1.0; /*fully elastic*/

                double inv_mass_a = 1.0 / a.mass;

                double inv_mass_b = 1.0 / b.mass;

                double impulse_mag = -(1.0 + restitution) * vel_along_normal / (inv_mass_a + inv_mass_b);

                double impulse_x = impulse_mag * nx;

                double impulse_y = impulse_mag * ny;

                a.vx -= impulse_x * inv_mass_a;

                a.vy -= impulse_y * inv_mass_a;

                b.vx += impulse_x * inv_mass_b;

                b.vy += impulse_y * inv_mass_b;

            }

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