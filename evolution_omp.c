/* Simulation of Life Evolution
 *
 * Original work:
 * Copyright (c) 2020 Arturo Gonzalez Escribano
 * Version 1.3 - Sequential reference implementation
 *
 * Modified work:
 * Copyright (c) 2026 Maria J. Martin
 * Modifications:
 *  - Reorganized the sequential code into functions
 *  - Removed the debug mode
 *
 * This work is licensed under the Creative Commons
 * Attribution-ShareAlike 4.0 International License (CC BY-SA 4.0).
 * https://creativecommons.org/licenses/by-sa/4.0/
 */
#include<stdio.h>
#include<stdlib.h>
#include<string.h>
#include<math.h>
#include<float.h>
#include<stdbool.h>
#include<sys/time.h>
#include<omp.h>

#define PRECISION			1000000
#define ENERGY_NEED_TO_LIVE		PRECISION / 10
#define ENERGY_NEED_TO_MOVE		PRECISION
#define ENERGY_SPEND_TO_LIVE		PRECISION / 5
#define ENERGY_SPEND_TO_MOVE		PRECISION
#define ENERGY_NEED_TO_SPLIT		PRECISION * 20

/* 
 * Function to get wall time
 */
double cp_Wtime(){
	struct timeval tv;
	gettimeofday(&tv, NULL);
	return tv.tv_sec + 1.0e-6 * tv.tv_usec;
}

/* 
 * Portable trigonometric functions 
 * Sine approximated by its Taylor polynomial of degree 7
 * They are good enough for the purposes of this simulation
 *
 * sin(a) = a - a^3/3! + a^5/5! - a^7/7!
 *
 * Input: Angle in radians, range 0:2*PI
 */ 
float taylor_sinf( float angle ) {
        if ( angle > M_PI ) angle -= 2 * M_PI;
        float angle3 = angle * angle * angle;
        float angle5 = angle3 * angle * angle;
        float angle7 = angle5 * angle * angle;
        return angle - angle3 / 6 + angle5 / 120 - angle7 / 5040;
}
float taylor_cosf( float angle ) {
        float turnedAngle = angle + M_PI/2;
        return taylor_sinf( turnedAngle );
}

/* Structure to store data of a cell */
typedef struct {
	float pos_row, pos_col;		// Position
	float mov_row, mov_col;		// Direction of movement
	float choose_mov[3];		// Genes: Probabilities of 0 turning-left; 1 advance; 2 turning-right
	int storage;			// Food/Energy stored
	int age;			// Number of steps that the cell has been alive
	unsigned short random_seq[3];	// Status value of its particular random sequence
	bool alive;			// Flag indicating if the cell is still alive
} Cell;


/* Structure for simulation statistics */
typedef struct {
	int history_total_cells;	// Accumulated number of cells created
	int history_dead_cells;		// Accumulated number of dead cells
	int history_max_alive_cells;	// Maximum number of cells alive in a step
	int history_max_new_cells;	// Maximum number of cells created in a step
	int history_max_dead_cells;	// Maximum number of cells died in a step
	int history_max_age;		// Maximum age achieved by a cell
	int history_max_food;		// Maximum food level in a position of the culture
} Statistics;


/* 
 * Macro function to simplify accessing with two coordinates to a flattened array
 * 	This macro-function can be changed and/or optimized by the students
 *
 */
#define accessMat( arr, exp1, exp2 )	arr[ (int)(exp1) * columns + (int)(exp2) ]

/*
 * Function: Choose a new direction of movement for a cell
 * 	This function can be changed and/or optimized by the students
 */
void cell_new_direction( Cell *cell ) {
	float angle = (float)(2 * M_PI * erand48( cell->random_seq ));
	cell->mov_row = taylor_sinf( angle );
	cell->mov_col = taylor_cosf( angle );
}

/*
 * Function: Mutation of the movement genes on a new cell
 * 	This function can be changed and/or optimized by the students
 */
void cell_mutation( Cell *cell ) {
	/* 1. Select which genes change:
	 	0 Left grows taking part of the Advance part
	 	1 Advance grows taking part of the Left part
	 	2 Advance grows taking part of the Right part
	 	3 Right grows taking part of the Advance part
	*/
	int mutation_type = (int)(4 * erand48( cell->random_seq ));
	/* 2. Select the amount of mutation (up to 50%) */
	float mutation_percentage = (float)(0.5 * erand48( cell->random_seq ));
	/* 3. Apply the mutation */
	float mutation_value;
	switch( mutation_type ) {
		case 0:
			mutation_value = cell->choose_mov[1] * mutation_percentage;
			cell->choose_mov[1] -= mutation_value;
			cell->choose_mov[0] += mutation_value;
			break;
		case 1:
			mutation_value = cell->choose_mov[0] * mutation_percentage;
			cell->choose_mov[0] -= mutation_value;
			cell->choose_mov[1] += mutation_value;
			break;
		case 2:
			mutation_value = cell->choose_mov[2] * mutation_percentage;
			cell->choose_mov[2] -= mutation_value;
			cell->choose_mov[1] += mutation_value;
			break;
		case 3:
			mutation_value = cell->choose_mov[1] * mutation_percentage;
			cell->choose_mov[1] -= mutation_value;
			cell->choose_mov[2] += mutation_value;
			break;
		default:
			fprintf(stderr,"Error: Imposible type of mutation\n");
			exit( EXIT_FAILURE );
	}
	/* 4. Correct potential precision problems */
	cell->choose_mov[2] = 1.0f - cell->choose_mov[1] - cell->choose_mov[0];
}

/*
 * Function: Print usage line in stderr
 */
void show_usage( char *program_name ) {
	fprintf(stderr,"Usage: %s ", program_name );
	fprintf(stderr,"<rows> <columns> <maxIter> <max_food> <food_density> <food_level> <short_rnd1> <short_rnd2> <short_rnd3> <num_cells>\n");
	fprintf(stderr,"\tOptional arguments for special food spot: [ <row> <col> <size_rows> <size_cols> <density> <level> ]\n");
	fprintf(stderr,"\n");
}


/*
 * Function: Allocate and initialize the culture surface (no food) and the ancillary cell counter
 */
void init_culture( int rows, int columns, int **culture, short **culture_cells ) {
	int i, j;
	int *culture_ptr = (int *)malloc( sizeof(int) * (size_t)rows * (size_t)columns );
	short *culture_cells_ptr = (short *)malloc( sizeof(short) * (size_t)rows * (size_t)columns );
	if ( culture_ptr == NULL || culture_cells_ptr == NULL ) {
		fprintf(stderr,"-- Error allocating culture structures for size: %d x %d \n", rows, columns );
		exit( EXIT_FAILURE );
	}
	// OpenMP: rows are independent -> split the rows among the threads
	#pragma omp parallel for private(j)
	for( i=0; i<rows; i++ )
		for( j=0; j<columns; j++ ) 
			accessMat( culture_ptr, i, j ) = 0;
	*culture = culture_ptr;
	*culture_cells = culture_cells_ptr;
}

/*
 * Function: Initialize the data of one initial cell (its random sequence is already set)
 */
void cell_init( Cell *cell, int rows, int columns ) {
	cell->alive = true;
	// Initial age: Between 1 and 20 
	cell->age = 1 + (int)(19 * erand48( cell->random_seq ));
	// Initial storage: Between 10 and 20 units
	cell->storage = (int)(10 * PRECISION + 10 * PRECISION * erand48( cell->random_seq ));
	// Initial position: Anywhere in the culture arena
	cell->pos_row = (float)(rows * erand48( cell->random_seq ));
	cell->pos_col = (float)(columns * erand48( cell->random_seq ));
	// Movement direction: Unity vector in a random direction
	cell_new_direction( cell );
	// Movement genes: Probabilities of advancing or changing direction: The sum should be 1.00
	cell->choose_mov[0] = 0.33f;
	cell->choose_mov[1] = 0.34f;
	cell->choose_mov[2] = 0.33f;
}

/*
 * Function: Initialize all the initial cells
 */
void init_cells( Cell *cells, int num_cells, int rows, int columns ) {
	int i;
	// OpenMP: each cell uses only its own random sequence -> independent iterations
	#pragma omp parallel for
	for( i=0; i<num_cells; i++ )
		cell_init( &cells[i], rows, columns );
}

/*
 * Function: Drop new food sources in a rectangular region of the culture
 * 	(the whole culture is the region: row0=0, col0=0, size_rows=rows, size_cols=columns)
 * 	NOT parallelized: all the iterations take numbers from the same random
 * 	sequence (random_seq), and they must be taken in the same order as in the
 * 	sequential code, or the simulation results change.
 */
void spread_food( int *culture, int columns, int row0, int col0, int size_rows, int size_cols, 
		float density, float level, unsigned short *random_seq ) {
	int i;
	int num_new_sources = (int)(size_rows * size_cols * density);
	for (i=0; i<num_new_sources; i++) {
		int row = row0 + (int)(size_rows * erand48( random_seq ));
		int col = col0 + (int)(size_cols * erand48( random_seq ));
		int food = (int)( level * PRECISION * erand48( random_seq ));
		accessMat( culture, row, col ) = accessMat( culture, row, col ) + food;
	}
}

/*
 * Function: Clear the ancillary structure that counts alive cells in each position
 */
void clear_culture_cells( short *culture_cells, int rows, int columns ) {
	int i, j;
	// OpenMP: rows are independent -> split the rows among the threads
	#pragma omp parallel for private(j)
	for( i=0; i<rows; i++ )
		for( j=0; j<columns; j++ ) 
			accessMat( culture_cells, i, j ) = 0;
}

/*
 * Function: Move one cell (or let it die). 
 * 	Returns true if the cell is still alive after the step
 */
bool cell_move( Cell *cell, int rows, int columns ) {
	/* Check if the cell has the needed energy to move or keep alive */
	if ( cell->storage < ENERGY_NEED_TO_LIVE ) {
		// Cell has died
		cell->alive = false;
		return false;
	}
	if ( cell->storage < ENERGY_NEED_TO_MOVE ) {
		// Almost dying cell, it cannot move, only if enough food is dropped here it will survive
		cell->storage -= ENERGY_SPEND_TO_LIVE;
	}
	else {
		// Consume energy to move
		cell->storage -= ENERGY_SPEND_TO_MOVE;
			
		/* Choose movement direction */
		float prob = (float)erand48( cell->random_seq );
		if ( prob < cell->choose_mov[0] ) {
			// Turn left (90 degrees)
			float tmp = cell->mov_col;
			cell->mov_col = cell->mov_row;
			cell->mov_row = -tmp;
		}
		else if ( prob >= cell->choose_mov[0] + cell->choose_mov[1] ) {
			// Turn right (90 degrees)
			float tmp = cell->mov_row;
			cell->mov_row = cell->mov_col;
			cell->mov_col = -tmp;
		}
		// else do not change the direction
		
		/* Update position moving in the choosen direction*/
		cell->pos_row += cell->mov_row;
		cell->pos_col += cell->mov_col;
		// Periodic arena: Left/Rigth edges are connected, Top/Bottom edges are connected
		if ( cell->pos_row < 0 ) cell->pos_row += rows;
		if ( cell->pos_row >= rows ) cell->pos_row -= rows;
		if ( cell->pos_col < 0 ) cell->pos_col += columns;
		if ( cell->pos_col >= columns ) cell->pos_col -= columns;
	}
	return true;
}

/*
 * Function: Move all the cells, annotating the number of cells and the food to share in each position
 * 	Returns the number of cells that died in this step
 */
int move_cells( Cell *cells, int num_cells, int rows, int columns, int *culture, short *culture_cells, 
		int *food_to_share, Statistics *sim_stat ) {
	int i;
	int step_dead_cells = 0;
	int max_age = sim_stat->history_max_age;
	/* OpenMP: each cell uses its own random sequence -> independent iterations
	 * 	- step_dead_cells: each thread counts its own dead cells, summed at the end (reduction +)
	 * 	- max_age: each thread keeps its own maximum, combined at the end (reduction max)
	 * 	- culture_cells: two cells can move to the same position -> atomic
	 * 	- culture: only read here -> no problem
	 */
	#pragma omp parallel for reduction(+:step_dead_cells) reduction(max:max_age)
	for (i=0; i<num_cells; i++) {
		if ( cells[i].alive ) {
			cells[i].age ++;
			// Statistics: Max age of a cell in the simulation history
			if ( cells[i].age > max_age ) max_age = cells[i].age;

			if ( ! cell_move( &cells[i], rows, columns ) ) {
				step_dead_cells ++;
				continue;
			}
			/* Annotate that there is one more cell in this culture position */
			#pragma omp atomic
			accessMat( culture_cells, cells[i].pos_row, cells[i].pos_col ) += 1;
			/* Annotate the amount of food to be shared in this culture position */
			food_to_share[i] = accessMat( culture, cells[i].pos_row, cells[i].pos_col );
		}
	}
	sim_stat->history_max_age = max_age;
	return step_dead_cells;
}

/*
 * Function: Split a cell, storing the new cell in 'child'
 */
void cell_split( Cell *parent, Cell *child ) {
	// New cell is a copy of parent cell
	*child = *parent;

	// Split energy stored and update age in both cells
	parent->storage /= 2.0f;
	child->storage /= 2.0f;
	parent->age = 1;
	child->age = 1;

	// Random seed for the new cell, obtained using the parent random sequence
	child->random_seq[0] = (unsigned short)nrand48( parent->random_seq );
	child->random_seq[1] = (unsigned short)nrand48( parent->random_seq );
	child->random_seq[2] = (unsigned short)nrand48( parent->random_seq );

	// Both cells start in random directions
	cell_new_direction( parent );
	cell_new_direction( child );

	// Mutations of the movement genes in both cells
	cell_mutation( parent );
	cell_mutation( child );
}

/*
 * Function: Cell actions: food harvesting and splitting
 * 	The child of cell i (if any) is stored in new_cells[i], and has_child[i] = 1.
 * 	Returns the number of new cells created
 *
 * 	OpenMP: in the sequential code the child goes to new_cells[step_new_cells-1],
 * 	so every iteration depends on the counter of the iterations before it.
 * 	Using new_cells[i] removes this dependence: the iterations are independent.
 * 	The children are put in order later, in join_cell_lists().
 * 	step_new_cells is a sum -> reduction(+)
 */
int cell_actions( Cell *cells, int num_cells, Cell *new_cells, char *has_child, int columns, 
		short *culture_cells, int *food_to_share, Statistics *sim_stat ) {
	int i;
	int step_new_cells = 0;
	#pragma omp parallel for reduction(+:step_new_cells)
	for (i=0; i<num_cells; i++) {
		has_child[i] = 0;
		if ( cells[i].alive ) {
			/* Food harvesting */
			int food = food_to_share[i];
			short count = accessMat( culture_cells, cells[i].pos_row, cells[i].pos_col );
			int my_food = food / count;
			cells[i].storage += my_food;

			/* Split cell if the conditions are met: Enough maturity and energy */
			if ( cells[i].age > 30 && cells[i].storage > ENERGY_NEED_TO_SPLIT ) {
				step_new_cells ++;
				has_child[i] = 1;
				cell_split( &cells[i], &new_cells[i] );
			}
		}
	}
	sim_stat->history_total_cells += step_new_cells;
	return step_new_cells;
}

/*
 * Function: Clean the food consumed by the cells in the culture data structure
 */
void clean_consumed_food( Cell *cells, int num_cells, int columns, int *culture ) {
	int i;
	// OpenMP: independent iterations. Two cells at the same position both write 0:
	// same value, but still a data race for OpenMP -> atomic write
	#pragma omp parallel for
	for (i=0; i<num_cells; i++) {
		if ( cells[i].alive ) {
			#pragma omp atomic write
			accessMat( culture, cells[i].pos_row, cells[i].pos_col ) = 0;
		}
	}
}

/*
 * Function: Remove dead cells from the list, moving alive cells to the left.
 * 	Reduces the storage space of the list. Returns the new number of cells
 * 	NOT parallelized: free_position depends on all the iterations before,
 * 	and the list is changed in place. It is a short, cheap loop.
 */
int remove_dead_cells( Cell **cells, int num_cells ) {
	int i;
	int free_position = 0;
	int alive_in_main_list = 0;
	for( i=0; i<num_cells; i++ ) {
		if ( (*cells)[i].alive ) {
			alive_in_main_list ++;
			if ( free_position != i ) {
				(*cells)[free_position] = (*cells)[i];
			}
			free_position ++;
		}
	}
	*cells = (Cell *)realloc( *cells, sizeof(Cell) * alive_in_main_list );
	return alive_in_main_list;
}

/*
 * Function: Join the old cells list and the new cells list. Returns the new number of cells
 * 	The child of cell j is in new_cells[j] when has_child[j] == 1 (see cell_actions).
 * 	Children are added in the order of their parents, as in the sequential code.
 * 	NOT parallelized: the position of each child depends on the children before it.
 */
int join_cell_lists( Cell **cells, int num_cells, Cell *new_cells, char *has_child, 
		int old_num_cells, int step_new_cells ) {
	int j;
	if ( step_new_cells > 0 ) {
		*cells = (Cell *)realloc( *cells, sizeof(Cell) * ( num_cells + step_new_cells ) );
		for (j=0; j<old_num_cells; j++)
			if ( has_child[j] ) {
				(*cells)[ num_cells ] = new_cells[ j ];
				num_cells ++;
			}
	}
	return num_cells;
}

/*
 * Function: Decrease non-harvested food. Returns the maximum food level in the culture
 */
int decrease_food( int *culture, int rows, int columns ) {
	int i, j;
	int current_max_food = 0;
	// OpenMP: positions are independent; the maximum is a reduction(max)
	#pragma omp parallel for private(j) reduction(max:current_max_food)
	for( i=0; i<rows; i++ )
		for( j=0; j<columns; j++ ) {
			accessMat( culture, i, j ) = (int)( accessMat(culture, i, j) * 0.95f ); // Reduce 5%
			if ( accessMat( culture, i, j ) > current_max_food ) 
				current_max_food = accessMat( culture, i, j );
		}
	return current_max_food;
}

/*
 * Function: Update the statistics at the end of a simulation step
 */
void update_statistics( Statistics *sim_stat, int current_max_food, int step_new_cells, 
		int step_dead_cells, int num_cells_alive ) {
	// Statistics: Max food
	if ( current_max_food > sim_stat->history_max_food ) sim_stat->history_max_food = current_max_food;
	// Statistics: Max new cells per step
	if ( step_new_cells > sim_stat->history_max_new_cells ) sim_stat->history_max_new_cells = step_new_cells;
	// Statistics: Accumulated dead and Max dead cells per step
	sim_stat->history_dead_cells += step_dead_cells;
	if ( step_dead_cells > sim_stat->history_max_dead_cells ) sim_stat->history_max_dead_cells = step_dead_cells;
	// Statistics: Max alive cells per step
	if ( num_cells_alive > sim_stat->history_max_alive_cells ) sim_stat->history_max_alive_cells = num_cells_alive;
}

/*
 * MAIN PROGRAM
 */
int main(int argc, char *argv[]) {
	int i,j;

	// Simulation data
	int max_iter;			// Maximum number of simulation steps
	int rows, columns;		// Cultivation area sizes
	int *culture = NULL;		// Cultivation area values
	short *culture_cells = NULL;	// Ancillary structure to count the number of cells in a culture space

	int max_food;			// Maximum level of food on any position
	float food_density;		// Number of food sources introduced per step
	float food_level;		// Maximum number of food level in a new source

	bool food_spot_active = false;	// Special food spot: Active
	int food_spot_row = 0;		// Special food spot: Initial row
	int food_spot_col = 0;		// Special food spot: Initial row
	int food_spot_size_rows = 0;	// Special food spot: Rows size
	int food_spot_size_cols = 0;	// Special food spot: Cols size
	float food_spot_density = 0.0f;	// Special food spot: Food density
	float food_spot_level = 0.0f;	// Special food spot: Food level

	unsigned short init_random_seq[3];	// Status of the init random sequence
	unsigned short food_random_seq[3];	// Status of the food random sequence
	unsigned short food_spot_random_seq[3];	// Status of the special food spot random sequence

	int	num_cells;		// Number of cells currently stored in the list
	Cell	*cells;			// List to store cells information

	// Statistics
	Statistics sim_stat;	
	sim_stat.history_total_cells = 0;
	sim_stat.history_dead_cells = 0;
	sim_stat.history_max_alive_cells = 0;
	sim_stat.history_max_new_cells = 0;
	sim_stat.history_max_dead_cells = 0;
	sim_stat.history_max_age = 0;
	sim_stat.history_max_food = 0.0f;

	/* 1. Read simulation arguments */
	/* 1.1. Check minimum number of arguments */
	if (argc < 11) {
		fprintf(stderr, "-- Error: Not enough arguments when reading configuration from the command line\n\n");
		show_usage( argv[0] );
		exit( EXIT_FAILURE );
	}

	/* 1.2. Read culture sizes, maximum number of iterations */
	rows = atoi( argv[1] );
	columns = atoi( argv[2] );
	max_iter = atoi( argv[3] );

	/* 1.3. Food data */
	max_food = atof( argv[4] );
	food_density = atof( argv[5] );
	food_level = atof( argv[6] );

	/* 1.4. Read random sequences initializer */
	for( i=0; i<3; i++ ) {
		init_random_seq[i] = (unsigned short)atoi( argv[7+i] );
	}

	/* 1.5. Read number of cells */
	num_cells = atoi( argv[10] );

	/* 1.6. Read special food spot */
	if (argc > 11 ) {
		if ( argc < 17 ) {
			fprintf(stderr, "-- Error in number of special-food-spot arguments in the command line\n\n");
			show_usage( argv[0] );
			exit( EXIT_FAILURE );
		}
		else {
			food_spot_active = true;
			food_spot_row = atoi( argv[11] );
			food_spot_col = atoi( argv[12] );
			food_spot_size_rows = atoi( argv[13] );
			food_spot_size_cols = atoi( argv[14] );
			food_spot_density = atof( argv[15] );
			food_spot_level = atof( argv[16] );

			// Check non-used trailing arguments
			if ( argc > 17 ) {
				fprintf(stderr, "-- Error: too many arguments in the command line\n\n");
				show_usage( argv[0] );
				exit( EXIT_FAILURE );
			}
		}
	}


	/* 1.8. Initialize random sequences for food dropping */
	for( i=0; i<3; i++ ) {
		food_random_seq[i] = (unsigned short)nrand48( init_random_seq );
		food_spot_random_seq[i] = (unsigned short)nrand48( init_random_seq );
	}

	/* 1.9. Initialize random sequences of cells */
	cells = (Cell *)malloc( sizeof(Cell) * (size_t)num_cells );
	if ( cells == NULL ) {
		fprintf(stderr,"-- Error allocating: %d cells\n", num_cells );
		exit( EXIT_FAILURE );
	}
	for( i=0; i<num_cells; i++ ) {
		// Initialize the cell ramdom sequences
		for( j=0; j<3; j++ ) 
			cells[i].random_seq[j] = (unsigned short)nrand48( init_random_seq );
	}

	/* 2. Start global timer */
	double ttotal = cp_Wtime();

/*
 *
 * START HERE: DO NOT CHANGE THE CODE ABOVE THIS POINT
 *
 */

	/* 3. Initialize culture surface and initial cells */
	init_culture( rows, columns, &culture, &culture_cells );
	init_cells( cells, num_cells, rows, columns );

	// Statistics: Initialize total number of cells, and max. alive
	sim_stat.history_total_cells = num_cells;
	sim_stat.history_max_alive_cells = num_cells;


	/* 4. Simulation */
	int current_max_food = 0;
	int num_cells_alive = num_cells;
	int iter;
	int max_food_int = max_food * PRECISION;
	for( iter=0; iter<max_iter && current_max_food <= max_food_int && num_cells_alive > 0; iter++ ) {
		/* 4.1. Spreading new food: across the whole culture and in the special food spot */
		spread_food( culture, columns, 0, 0, rows, columns, food_density, food_level, food_random_seq );
		if ( food_spot_active )
			spread_food( culture, columns, food_spot_row, food_spot_col, food_spot_size_rows, food_spot_size_cols, 
					food_spot_density, food_spot_level, food_spot_random_seq );

		/* 4.2. Prepare ancillary data structures */
		clear_culture_cells( culture_cells, rows, columns );
		int *food_to_share = (int *)malloc( sizeof(int) * num_cells );
		if ( food_to_share == NULL ) {
			fprintf(stderr,"-- Error allocating food_to_share structures for size: %d x %d \n", rows, columns );
			exit( EXIT_FAILURE );
		}

		/* 4.3. Cell movements */
		int step_dead_cells = move_cells( cells, num_cells, rows, columns, culture, culture_cells, food_to_share, &sim_stat );
		num_cells_alive -= step_dead_cells;

		/* 4.4. Cell actions: space for the list of new cells (maximum number of new cells is num_cells) */
		Cell *new_cells = (Cell *)malloc( sizeof(Cell) * num_cells );
		char *has_child = (char *)malloc( sizeof(char) * num_cells );	// has_child[i] = 1 if cell i split
		if ( new_cells == NULL || has_child == NULL ) {
			fprintf(stderr,"-- Error allocating new cells structures for: %d cells\n", num_cells );
			exit( EXIT_FAILURE );
		}
		int step_new_cells = cell_actions( cells, num_cells, new_cells, has_child, columns, culture_cells, food_to_share, &sim_stat );
		num_cells_alive += step_new_cells;

		/* 4.5. Clean ancillary data structures */
		clean_consumed_food( cells, num_cells, columns, culture );
		free( food_to_share );

		/* 4.6. Clean dead cells from the original list */
		int old_num_cells = num_cells;		// size of new_cells and has_child
		num_cells = remove_dead_cells( &cells, num_cells );

		/* 4.7. Join cell lists: Old and new cells list */
		num_cells = join_cell_lists( &cells, num_cells, new_cells, has_child, old_num_cells, step_new_cells );
		free( new_cells );
		free( has_child );

		/* 4.8. Decrease non-harvested food */
		current_max_food = decrease_food( culture, rows, columns );

		/* 4.9. Statistics */
		update_statistics( &sim_stat, current_max_food, step_new_cells, step_dead_cells, num_cells_alive );

	}

	
/*
 *
 * STOP HERE: DO NOT CHANGE THE CODE BELOW THIS POINT
 *
 */

	/* 5. Stop global time */
	ttotal = cp_Wtime() - ttotal;

	/* 6. Output for leaderboard */
	printf("\n");
	/* 6.1. Total computation time */
	printf("Time: %lf\n", ttotal );

	/* 6.2. Results: Number of iterations and other statistics */
	printf("Result: %d, ", iter);
	printf("%d, %d, %d, %d, %d, %d, %d, %f\n", 
		num_cells_alive, 
		sim_stat.history_total_cells, 
		sim_stat.history_dead_cells, 
		sim_stat.history_max_alive_cells, 
		sim_stat.history_max_new_cells, 
		sim_stat.history_max_dead_cells, 
		sim_stat.history_max_age,
		(float)sim_stat.history_max_food / PRECISION
	);

	/* 7. Free resources */	
	free( culture );
	free( culture_cells );
	free( cells );

	/* 8. End */
	return 0;
}
