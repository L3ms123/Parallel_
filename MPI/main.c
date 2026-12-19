/**
 *  main.c
 *
 *  Arxiu reutilitzat de l'assignatura de Computació d'Altes Prestacions de
 * l'Escola d'Enginyeria de la Universitat Autònoma de Barcelona Created on: 31
 * gen. 2019 Last modified: fall 24 (curs 24-25) Author: ecesar, asikora
 *  Modified: Blanca Llauradó, Christian Germer
 *
 *  Descripció:
 *  Funció que entrena la xarxa neuronal definida + Funció que fa el test del
 * model entrenat + programa principal.
 *
 *  @todo: modificar funció d'entrenament per utilitzar epochs i batchs!!!
 *        Epochs, fet (23/01/25)
 *        Batchs implica canviar les funcions de back_propagation i
 * update_weights de training.c, de moment ho deixem com està Revisar
 * print_recognized
 */

#include "main.h"

#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>

//-----------FREE INPUT------------
void freeInput(int np, char** input) {
    for (int i = 0; i < np; i++)
        free(input[i]);
    free(input);
}

//-----------PRINTRECOGNIZED------------
void printRecognized(int p, layer Output) {
    int imax = 0;

    for (int i = 1; i < num_out_layer; i++)
        if (Output.actv[i] > Output.actv[imax])
            imax = i;

    if (imax == Validation[p])
        total++;

    if (debug == 2) {
        printf("Patró %d sembla %c i és %d", p, '0' + imax,
               Validation[p]);
        for (int k = 0; k < num_out_layer; k++)
            printf("   %f", Output.actv[k]);
        printf("\n");
    }
}

/**
 * @brief Entrena la xarxa neuronal en base al conjunt d'entrenament
 *
 * @details Primer carrega tots els patrons d'entrenament (loadPatternSet)
 *          Després realitza num_epochs iteracions d'entrenament.
 *          Cada epoch fa:
 *              - Determina aleatòriament l'ordre en que es consideraran els
 * patrons (per evitar overfitting)
 *              - Per cada patró d'entrenament fa el forward_prop (reconeixament
 * del patró pel model actual) i el back_prop i update_weights (ajustament de
 * pesos i biaxos per provar de millorar la precisió del model)
 *
 * @see loadPatternSet, feed_input, forward_prop, back_prop, update_weights,
 * freeInput
 *
 */
void train_neural_net() {
    if (rank == 0) printf("\nTraining...\n");

    if ((input = loadPatternSet(num_training_patterns, dataset_training_path,
                                1)) == NULL) {
        printf("Loading Patterns: Error!!\n");
        exit(-1);
    }

    int ranpat[num_training_patterns];

    for (int p = 0; p < num_training_patterns; p++)
        ranpat[p] = p;

    // Gradient Descent
    for (int it = 0; it < num_epochs; it++) {
        float loss = 0;
        // Train patterns randomly
        for (int p = 0; p < num_training_patterns; p++) {
            int x = rando();
            int np = (x * x) % num_training_patterns;
            int op = ranpat[p];
            ranpat[p] = ranpat[np];
            ranpat[np] = op;
        }

        for (int nb = 0; nb < num_training_patterns/batch_size; nb++) {
            init_deltas();
            // Each process takes one pattern of every nprocs inside the batch
            // (with 2 processes: rank 0 does patterns 0, 2, 4... and rank 1 does 1, 3, 5...).
            // All processes shuffled ranpat in the same way (same seed), so no
            // communication is needed to know which patterns belong to each one.
            for (int i = nb*batch_size + rank; i < (nb+1)*batch_size; i += nprocs) {
                int p = ranpat[i];

                feed_input(p);
                forward_prop();
                loss += compute_loss(p);
                back_prop(p);
            }
            // Add the dw and dbias of all processes. After this every process has
            // the same total as the sequential version, so all of them update
            // the weights in the same way and keep identical copies of the network.
            // Same layers and sizes as init_deltas() and update_weights().
            for (int l = 0; l < num_layers - 1; l++) {
                MPI_Allreduce(MPI_IN_PLACE, lay[l].dw, num_neurons[l + 1] * num_neurons[l],
                              MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
                MPI_Allreduce(MPI_IN_PLACE, lay[l].dbias, num_neurons[l],
                              MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
            }
            update_weights();
        }

        // Each process only has the loss of its own patterns: add them in process 0
        float total_loss = 0;
        MPI_Reduce(&loss, &total_loss, 1, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);
        if (rank == 0) printf("Epoch %d Loss: %f\n", it, total_loss/num_training_patterns);
        if (debug == 1) getchar();
    }
    freeInput(num_training_patterns, input);
}

/**
 * COMM_EPOCH version (experimental): the processes share out whole batches and
 * only communicate at the end of each epoch.
 *
 * Between communications each process updates its own copy of the weights, so
 * the copies become different. At the end of the epoch we compute the mean of
 * all the copies and every process continues from the same network.
 * The result is not the same as the sequential one, but there are far fewer
 * communications.
 */
void train_neural_net_epoch() {
    if (rank == 0) printf("\nTraining (COMM_EPOCH)...\n");

    if ((input = loadPatternSet(num_training_patterns, dataset_training_path,
                                1)) == NULL) {
        printf("Loading Patterns: Error!!\n");
        exit(-1);
    }

    int ranpat[num_training_patterns];

    for (int p = 0; p < num_training_patterns; p++)
        ranpat[p] = p;

    for (int it = 0; it < num_epochs; it++) {
        float loss = 0;
        // Same shuffle in all processes (same seed)
        for (int p = 0; p < num_training_patterns; p++) {
            int x = rando();
            int np = (x * x) % num_training_patterns;
            int op = ranpat[p];
            ranpat[p] = ranpat[np];
            ranpat[np] = op;
        }

        // Each process takes one batch of every nprocs and does it completely
        for (int nb = rank; nb < num_training_patterns/batch_size; nb += nprocs) {
            init_deltas();
            for (int i = nb*batch_size; i < (nb+1)*batch_size; i++) {
                int p = ranpat[i];

                feed_input(p);
                forward_prop();
                loss += compute_loss(p);
                back_prop(p);
            }
            // No communication here: only the local copy of the weights changes
            update_weights();
        }

        // End of the epoch: mean of the weights and bias of all processes
        for (int l = 0; l < num_layers - 1; l++) {
            int num_weights = num_neurons[l + 1] * num_neurons[l];

            MPI_Allreduce(MPI_IN_PLACE, lay[l].out_weights, num_weights,
                          MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
            MPI_Allreduce(MPI_IN_PLACE, lay[l].bias, num_neurons[l],
                          MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);

            for (int j = 0; j < num_weights; j++)
                lay[l].out_weights[j] /= nprocs;
            for (int j = 0; j < num_neurons[l]; j++)
                lay[l].bias[j] /= nprocs;
        }

        float total_loss = 0;
        MPI_Reduce(&loss, &total_loss, 1, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);
        if (rank == 0) printf("Epoch %d Loss: %f\n", it, total_loss/num_training_patterns);
    }
    freeInput(num_training_patterns, input);
}

//-----------TEST THE TRAINED NETWORK------------
void test_nn() {
    char** rSet;

    if (rank == 0) printf("\nTesting...\n");

    if ((rSet = loadPatternSet(num_test_patterns, dataset_test_path, 0)) ==
        NULL) {
        printf("Error!!\n");
        exit(-1);
    }

    // Each process tests one pattern of every nprocs (same split as in training)
    for (int i = rank; i < num_test_patterns; i += nprocs) {
        for (int j = 0; j < num_neurons[0]; j++)
            lay[0].actv[j] = rSet[i][j];

        forward_prop();
        printRecognized(i, lay[num_layers - 1]);
    }

    // Each process only counted the hits of its own patterns: add them in process 0
    int all_total = 0;
    MPI_Reduce(&total, &all_total, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0) printf("\nTotal encerts = %d (/%d) \n", all_total, num_test_patterns);
    freeInput(num_test_patterns, rSet);
}

//-----------MAIN-----------//
int main(int argc, char** argv) {
    // Start MPI and find out who we are (rank) and how many processes there are (nprocs)
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    if (rank == 0) printf("Running with %d MPI processes\n", nprocs);

    if (debug == 1)
        printf("argc = %d \n", argc);
    if (argc <= 1)
        readConfiguration("configuration/configfile.txt");
    else
        readConfiguration(argv[1]);

    if (debug == 1)
        printf("FINISH CONFIG \n");

    // Initialize the neural network module
    if (init() != SUCCESS_INIT) {
        printf("Error in Initialization...\n");
        exit(0);
    }

    // Start measuring time
    struct timeval begin;
    gettimeofday(&begin, 0);

    // Train (the version is chosen when compiling: see the Makefile)
#ifdef COMM_EPOCH
    train_neural_net_epoch();
#else
    train_neural_net();
#endif

    // Test
    test_nn();

    // Stop measuring time and calculate the elapsed time
    double elapsed = elapsedT(begin);

    if (dinit() != SUCCESS_DINIT)
        printf("Error in Dinitialization...\n");

    // Only process 0 prints the final time, so it does not appear repeated
    if (rank == 0) printf("\n\nGoodbye! (%f sec)\n\n", elapsed);

    // Close MPI before leaving
    MPI_Finalize();
    return 0;
}