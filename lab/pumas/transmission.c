#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "pumas.h"
#include "flux.h"

static struct pumas_medium medium = { 0, NULL };

static enum pumas_step single_medium(struct pumas_context * context,
    struct pumas_state * state, struct pumas_medium ** medium_ptr,
    double * step_ptr)
{
        if (medium_ptr != NULL) *medium_ptr = &medium;
        if (step_ptr != NULL) *step_ptr = 0.;
        return PUMAS_STEP_CHECK;
}

int main(void)
{
        const double masses[] = { 0., 25., 50., 100., 200., 400., 800., 1600.,
                2500., 6900. };
        const int mass_count = sizeof(masses) / sizeof(masses[0]);
        const double density = 2.65;
        const double kinetic_min = 1E-03, kinetic_max = 1E+04;
        const int draws = 200000;
        const unsigned long seed = 2077;

        struct pumas_physics * physics = NULL;
        pumas_physics_create(&physics, PUMAS_PARTICLE_MUON,
            "examples/data/materials.xml", NULL, NULL);
        pumas_physics_material_index(physics, "StandardRock", &medium.material);

        printf("# PUMAS commit 529976ef, StandardRock 2.65 g/cm3, vertical GCCLY spectrum,"
               " %d draws per point, seed %lu\n", draws, seed);
        printf("# mass_g_per_cm2 mode flux_m2_s_sr std_dev\n");
        const enum pumas_mode modes[] = { PUMAS_MODE_CSDA, PUMAS_MODE_STRAGGLED };
        const char * names[] = { "csda", "straggled" };
        for (int m = 0; m < 2; m++) {
                struct pumas_context * context = NULL;
                pumas_context_create(&context, physics, 0);
                pumas_context_random_seed_set(context, &seed);
                context->mode.energy_loss = modes[m];
                context->mode.direction = PUMAS_MODE_BACKWARD;
                context->mode.scattering = PUMAS_MODE_DISABLED;
                context->medium = &single_medium;
                context->event |= PUMAS_EVENT_LIMIT_DISTANCE;
                const double rk = log(kinetic_max / kinetic_min);
                for (int i = 0; i < mass_count; i++) {
                        const double thickness_m = masses[i] / density / 100.;
                        context->limit.distance =
                            (thickness_m <= 0.) ? 1E-06 : thickness_m;
                        double w = 0., w2 = 0.;
                        for (int n = 0; n < draws; n++) {
                                const double kf = kinetic_min *
                                    exp(rk * context->random(context));
                                const double cf =
                                    (context->random(context) > 0.5) ? 1 : -1;
                                struct pumas_state state = { .charge = cf,
                                        .energy = kf,
                                        .weight = 2. * kf * rk,
                                        .direction = { 0., 0., -1. } };
                                pumas_context_transport(context, &state, NULL, NULL);
                                const double wi = state.weight *
                                    flux_gccly(-state.direction[2], state.energy,
                                        state.charge);
                                w += wi;
                                w2 += wi * wi;
                        }
                        w /= draws;
                        const double sigma = sqrt((w2 / draws - w * w) / draws);
                        printf("%.1f %s %.6e %.3e\n", masses[i], names[m], w, sigma);
                        fflush(stdout);
                }
                pumas_context_destroy(&context);
        }
        pumas_physics_destroy(&physics);
        return EXIT_SUCCESS;
}
