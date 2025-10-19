import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import os
import random
from scipy.interpolate import interp1d
from datetime import timedelta
from pandas.tseries.offsets import BDay
import math
import logging
import sys
from datetime import datetime
import matplotlib.ticker as ticker

# Create the 'simulation_results_15y' directory if it doesn't exist
os.makedirs('simulation_results_15y', exist_ok=True)

# formatting function used later in the code
def format_as_integer(x, p):
    return f"{int(x):,}"

# # Set up logging
# log_filename = f'simulation_results_15y/simulation_log.txt'
# logging.basicConfig(
#     level=logging.INFO,
#     format='%(asctime)s - %(message)s',
#     handlers=[
#         logging.FileHandler(log_filename),
#         logging.StreamHandler(sys.stdout)
#     ]
# )

# # Replace print with logging.info
# def print(*args, **kwargs):
#     logging.info(' '.join(map(str, args)), **kwargs)

# At the beginning of your file, add this switch
INCLUDE_FIXED_GLIDE_PATHS = True  # Set to False if you don't want to include fixed glide paths

# Set problem specific constants
INITIAL_INVESTMENT = 50000
YEARS = 15
NUM_SIMULATIONS = 10000
NUM_GLIDE_PATHS = 500
NUM_PORTFOLIOS = 50
INFLATION_RATE = 0.02
RISK_FREE_RATE = 0.035
ACCEPTABLE_DEFICIT_PROBABILITY = 0.25  # 15%



# Print simulation parameters
print("\nSimulation Parameters:")
print(f"Initial Investment: ${INITIAL_INVESTMENT:,}")
print(f"Time Horizon: {YEARS} years")
print(f"Number of Simulations: {NUM_SIMULATIONS:,}")
print(f"Number of Glide Paths: {NUM_GLIDE_PATHS}")
print(f"Number of Portfolios: {NUM_PORTFOLIOS}")
print(f"Inflation Rate: {INFLATION_RATE*100:.1f}%")
print(f"Risk-Free Rate: {RISK_FREE_RATE*100:.1f}%")
print(f"Criteria: ")
print(f"Acceptable Probability of Deficit: {ACCEPTABLE_DEFICIT_PROBABILITY:.2%}")
print(f"Best glide path selected based on maximum Risk-Adjusted Upside Potential")
print()


# 1. Calculate inflation-adjusted future value
CURRENT_EXPENDITURE = 75000
FUTURE_EXPENDITURE = CURRENT_EXPENDITURE * (1 + INFLATION_RATE) ** YEARS
# Print expenditure in current price
print(f"Expenditure in current price: ${CURRENT_EXPENDITURE:.2f}")
print(f"Inflation-adjusted future expenditure given {INFLATION_RATE*100:.2f} inflation: ${FUTURE_EXPENDITURE:.2f}")


# 2. Set asset parameters
assets = {
    'SPY': {'return': 0.1, 'std_dev': 0.141, 'class': 'equity'},
    'AGG': {'return': 0.043, 'std_dev': 0.042, 'class': 'bond'},
    'CASH': {'return': RISK_FREE_RATE, 'std_dev': 0.0, 'class': 'cash'}
}

# Correlation matrix (you should replace this with actual historical data)
correlation_matrix = np.array([
    [1.0, -0.1, 0.0],
    [-0.1, 1.0, 0.0],
    [0.0, 0.0, 1.0]
])

# Print asset parameters assumptions
print("\nAsset Parameters Assumptions:")
for asset, params in assets.items():
    print(f"{asset}:")
    print(f"  Expected Return: {params['return']*100:.1f}%")
    print(f"  Standard Deviation: {params['std_dev']*100:.1f}%")
    print(f"  Asset Class: {params['class']}")
    print()

print("Correlation Matrix:")
asset_names = list(assets.keys())
print("    " + "   ".join(f"{name:>7}" for name in asset_names))
for i, row in enumerate(correlation_matrix):
    print(f"{asset_names[i]:3} " + "  ".join(f"{val:7.3f}" for val in row))
print()

# 3. Calculate efficient frontier

# Function to calculate portfolio return and volatility
def portfolio_performance(weights, returns, cov_matrix):
    portfolio_return = np.sum(returns * weights)
    portfolio_volatility = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    return portfolio_return, portfolio_volatility

# Function to minimize for efficient frontier
def neg_sharpe_ratio(weights, returns, cov_matrix, risk_free_rate):
    p_return, p_volatility = portfolio_performance(weights, returns, cov_matrix)
    return -(p_return - risk_free_rate) / p_volatility

# Constraints
def check_sum(weights):
    return np.sum(weights) - 1.0

# Efficient Frontier optimization
def efficient_frontier(returns, cov_matrix, risk_free_rate):
    num_assets = len(returns)
    args = (returns, cov_matrix, risk_free_rate)
    constraints = ({'type': 'eq', 'fun': check_sum})
    bound = (0.0, 1.0)
    bounds = tuple(bound for asset in range(num_assets))
    
    result = minimize(neg_sharpe_ratio, num_assets*[1./num_assets,], args=args,
                      method='SLSQP', bounds=bounds, constraints=constraints)
    
    return result.x

# Calculate efficient frontier
returns = np.array([assets[asset]['return'] for asset in ['SPY', 'AGG', 'CASH']])
std_devs = np.array([assets[asset]['std_dev'] for asset in ['SPY', 'AGG', 'CASH']])
cov_matrix = np.outer(std_devs, std_devs) * correlation_matrix

optimal_weights = efficient_frontier(returns, cov_matrix, RISK_FREE_RATE)

print("Optimal weights:")
for asset, weight in zip(['SPY', 'AGG', 'CASH'], optimal_weights):
    print(f"{asset}: {weight:.4f}")
print()
# Calculate optimal portfolio return and volatility
optimal_return, optimal_volatility = portfolio_performance(optimal_weights, returns, cov_matrix)

# Calculate efficient frontier points
def calculate_efficient_frontier(returns, cov_matrix, points=100):
    results = []
    for target_return in np.linspace(min(returns), max(returns), points):
        constraints = (
            {'type': 'eq', 'fun': check_sum},
            {'type': 'eq', 'fun': lambda w: portfolio_performance(w, returns, cov_matrix)[0] - target_return}
        )
        result = minimize(lambda w: portfolio_performance(w, returns, cov_matrix)[1],
                          len(returns)*[1./len(returns),],
                          method='SLSQP',
                          bounds=tuple((0,1) for _ in range(len(returns))),
                          constraints=constraints)
        results.append(result.x)
    return results

ef_weights = calculate_efficient_frontier(returns, cov_matrix)
ef_returns = [portfolio_performance(w, returns, cov_matrix)[0] for w in ef_weights]
ef_volatilities = [portfolio_performance(w, returns, cov_matrix)[1] for w in ef_weights]

# Generate num_portfolios number of portfolios along the efficient frontier
portfolios = []
for i in range(NUM_PORTFOLIOS):
    weight = i / (NUM_PORTFOLIOS - 1)
    p_weights = ef_weights[int(weight * (len(ef_weights) - 1))]
    portfolios.append(p_weights)

# Calculate returns and volatilities for the these portfolios
p_returns = [portfolio_performance(w, returns, cov_matrix)[0] for w in portfolios]
p_volatilities = [portfolio_performance(w, returns, cov_matrix)[1] for w in portfolios]

# Plot efficient frontier
plt.figure(figsize=(10, 6))
plt.plot(ef_volatilities, ef_returns, 'b-', label='Efficient Frontier')
plt.scatter(p_volatilities, p_returns, c='red', marker='o', s=30)  # Reduced marker size

# Label the portfolio points with slightly larger font and moved up
for i, (vol, ret) in enumerate(zip(p_volatilities, p_returns)):
    plt.annotate(f'p{i+1}', 
                 (vol, ret), 
                 xytext=(0, 5),  # Moved up
                 textcoords='offset points',
                 ha='center',
                 va='bottom',
                 fontsize=8)  # Slightly larger font size

# Plot the optimal portfolio
plt.scatter(optimal_volatility, optimal_return, c='green', marker='*', s=200, label='Optimal Sharpe Portfolio')
plt.xlabel('Volatility')
plt.ylabel('Expected Return')
plt.title('Efficient Frontier with Portfolios')
plt.legend()
plt.grid(True)
plt.xlim(left=0)  # Set x-axis to start from 0
plt.savefig('simulation_results_15y/efficient_frontier.png', dpi=300, bbox_inches='tight')
# plt.show()
plt.close()

# Create a list to store portfolio data
portfolio_data = []

# Populate the list with portfolio information
for i, portfolio in enumerate(portfolios, 1):
    spy_weight, agg_weight, cash_weight = portfolio
    portfolio_data.append({
        'Portfolio Number': i,
        'SPY Weight': spy_weight,
        'AGG Weight': agg_weight,
        'Cash Weight': cash_weight
    })

# Create a DataFrame from the portfolio data
df_portfolios = pd.DataFrame(portfolio_data)

# Save the DataFrame to an Excel file
excel_filename = 'simulation_results_15y/efficient_frontier_portfolios.xlsx'
df_portfolios.to_excel(excel_filename, index=False)

print(f"Efficient frontier portfolios saved to '{excel_filename}'")

# 4. Generate glide paths

# Add this function to read fixed paths from Excel
def read_fixed_paths(file_path):
    df = pd.read_excel(file_path, index_col=0)
    fixed_paths = df.to_dict('list')
    return fixed_paths

# Modify the generate_glide_paths function
def generate_glide_paths(path_length, num_portfolios, num_paths, fixed_paths=None):
    paths = []
    
    # Add fixed paths if the switch is True and fixed_paths are provided and not None
    if INCLUDE_FIXED_GLIDE_PATHS and fixed_paths is not None:
        for path_name, path in fixed_paths.items():
            paths.append(path)
        print(f"Added {len(fixed_paths)} fixed glide path(s)")
    
    # Calculate remaining paths to generate
    remaining_paths = num_paths - len(paths)
    
    # Generate random paths
    def linear_path():
        start = random.randint(1, num_portfolios)
        slope = (start - 1) / (path_length - 1)
        return [max(1, int(start - slope * i)) for i in range(path_length)]

    def normal_convex_path():
        start = random.randint(1, num_portfolios)
        convexity = random.uniform(2, 5)
        path = [max(1, int(start * ((path_length - i) / path_length) ** convexity)) for i in range(path_length)]
        path[-1] = 1  # Ensure the last element is 1
        return path

    def extreme_convex_path():
        start = random.randint(1, num_portfolios)
        convexity = random.uniform(6, 12)
        path = [max(1, int(start * ((path_length - i) / path_length) ** convexity)) for i in range(path_length)]
        path[-1] = 1
        return path

    def normal_concave_path():
        start = random.randint(1, num_portfolios)
        concavity = random.uniform(0.25, 0.5)
        path = [max(1, int(1 + (start - 1) * (1 - (i / path_length) ** (1/concavity)))) for i in range(path_length)]
        path[-1] = 1  # Ensure the last element is 1
        return path

    def extreme_concave_path():
        start = random.randint(1, num_portfolios)
        concavity = random.uniform(0.01, 0.2)
        path = [max(1, int(1 + (start - 1) * (1 - (i / path_length) ** (1/concavity)))) for i in range(path_length)]
        path[-1] = 1
        return path

    def s_shaped_path_drop_flat_drop():
        start = random.randint(1, num_portfolios)
        mid = random.randint(start // 4, start // 2)
        path = []
        for i in range(path_length):
            if i < path_length // 3:
                path.append(max(1, int(start - (start - mid) * (i / (path_length // 3)) ** 2)))
            elif i < 2 * path_length // 3:
                path.append(mid)
            else:
                path.append(max(1, int(mid - (mid - 1) * ((i - 2 * path_length // 3) / (path_length // 3)) ** 2)))
        path[-1] = 1
        return path

    def s_shaped_path_flat_drop_flat():
        start = random.randint(1, num_portfolios)
        end = random.randint(1, start // 4 + 1)
        path = []
        for i in range(path_length):
            if i < path_length // 3:
                path.append(start)
            elif i < 2 * path_length // 3:
                path.append(max(1, int(start - (start - end) * ((i - path_length // 3) / (path_length // 3)) ** 2)))
            else:
                path.append(end)
        path[-1] = 1
        return path

    def flat_path():
        start = random.randint(1, num_portfolios)
        path = [start] * (path_length - 1)  # Create a flat path
        path.append(1)  # Add the final drop to 1
        return path

    # Update the path_generators list
    path_generators = [
        linear_path, 
        normal_convex_path, extreme_convex_path, 
        normal_concave_path, extreme_concave_path, 
        s_shaped_path_drop_flat_drop, s_shaped_path_flat_drop_flat,
        flat_path  # Add the new path type here
    ]

    def add_randomness(path):
        for i in range(1, len(path) - 1):  # Don't modify the last element
            path[i] += random.randint(-1, 1)
            path[i] = max(1, min(path[i], path[i-1]))  # Ensure non-increasing and >= 1
        return path

    path_types = path_generators * (remaining_paths // len(path_generators))
    path_types += random.sample(path_generators, remaining_paths % len(path_generators))
    random.shuffle(path_types)

    for path_func in path_types:
        path = path_func()
        if path_func != flat_path:  # Only add randomness to non-flat paths
            path = add_randomness(path)
        paths.append(path)
    
    return paths

# When calling generate_glide_paths, modify it like this:
if INCLUDE_FIXED_GLIDE_PATHS:
    fixed_paths_file = 'FixedGlidePaths_15y.xlsx'
    try:
        fixed_paths = read_fixed_paths(fixed_paths_file)
        if fixed_paths is None:
            print(f"Warning: No fixed paths were read from {fixed_paths_file}")
    except Exception as e:
        print(f"Error reading fixed paths: {e}")
        fixed_paths = None
else:
    fixed_paths = None

glide_paths = generate_glide_paths(YEARS, NUM_PORTFOLIOS, NUM_GLIDE_PATHS, fixed_paths)

# Create a dictionary to store all glide paths
glide_paths_dict = {'Year': range(1, YEARS + 1)}

# Add each glide path to the dictionary
for i, path in enumerate(glide_paths, 1):
    glide_paths_dict[f'Path_{i}'] = path

# Create the DataFrame all at once
df_glide_paths = pd.DataFrame(glide_paths_dict)

# Save the DataFrame to an Excel file
excel_filename = 'simulation_results_15y/AllGlidePaths.xlsx'
df_glide_paths.to_excel(excel_filename, index=False)

print(f"\nAll glide paths have been saved to '{excel_filename}'")

# After generating glide paths, print information about fixed paths
if INCLUDE_FIXED_GLIDE_PATHS and fixed_paths:
    print(f"\nNumber of fixed paths added: {len(fixed_paths)}")


# Plot the glide paths
def plot_glide_paths(paths):
    num_paths = len(paths)
    num_rows = 5
    num_cols = 2
    paths_per_subplot = num_paths // (num_rows * num_cols)
    
    fig, axs = plt.subplots(num_rows, num_cols, figsize=(20, 25), squeeze=False)
    fig.suptitle('Glide Paths Visualization', fontsize=20)
    
    for i in range(num_rows):
        for j in range(num_cols):
            ax = axs[i, j]
            subplot_index = i * num_cols + j
            start_idx = subplot_index * paths_per_subplot
            end_idx = min((subplot_index + 1) * paths_per_subplot, num_paths)
            
            for k in range(start_idx, end_idx):
                path = paths[k]
                ax.plot(range(1, len(path)+1), path, marker='o') # label=f'Path {k+1}'
            
            ax.set_xlabel('Year', fontsize=8)
            ax.set_ylabel('Portfolio', fontsize=8)
            ax.set_title(f'Glide Paths {start_idx+1} to {end_idx}', fontsize=10)
            ax.set_xticks(range(1, YEARS+1))
            ax.set_yticks(range(1, NUM_PORTFOLIOS+1))
            ax.set_ylim(0.5, NUM_PORTFOLIOS+0.5)
            ax.grid(True)
            # ax.legend(loc='center left', bbox_to_anchor=(1.05, 0.5), fontsize=6)
            ax.tick_params(axis='both', which='major', labelsize=8)

    plt.tight_layout(rect=[0, 0, 0.95, 0.95], h_pad=2, w_pad=4)
    plt.savefig('simulation_results_15y/all_glide_paths.png', dpi=300, bbox_inches='tight')
    plt.close()

# Plot the glide paths
plot_glide_paths(glide_paths)

# 5. Monte Carlo simulation
def generate_random_matrix():
    DAYS_PER_YEAR = 252  # Assuming 252 trading days per year
    num_assets = len(assets) + 1  # +1 for cash
    total_days = YEARS * DAYS_PER_YEAR
    
    # Calculate daily mean returns
    daily_mean_returns = np.array([assets[asset]['return'] for asset in ['SPY', 'AGG']] + [RISK_FREE_RATE]) / DAYS_PER_YEAR
    # print("Daily mean returns:", daily_mean_returns)
    # Generate the random matrix
    random_matrix = np.random.multivariate_normal(
        mean=daily_mean_returns,
        cov=cov_matrix / DAYS_PER_YEAR,
        size=(NUM_SIMULATIONS, total_days)
    )
    
    # Print annualized mean and standard deviation for each simulation
    for i in range(NUM_SIMULATIONS):
        simulation_mean = np.mean(random_matrix[i])
        simulation_std = np.std(random_matrix[i])
        annualized_mean = simulation_mean* DAYS_PER_YEAR
        annualized_std = simulation_std * np.sqrt(DAYS_PER_YEAR)
        # print(f"Simulation {i+1}: Annualized Mean = {annualized_mean:.6f}, Annualized Std Dev = {annualized_std:.6f}")
    return random_matrix

# Generate the random matrix once
random_returns = generate_random_matrix()

# Simplified simulation function
def simulate_portfolio(glide_path):
    results = np.zeros(NUM_SIMULATIONS)
    for sim in range(NUM_SIMULATIONS):
        portfolio_value = INITIAL_INVESTMENT
        for year in range(YEARS):
            weights = portfolios[glide_path[year] - 1]
            year_start = year * 252
            year_end = (year + 1) * 252
            year_returns = random_returns[sim, year_start:year_end]
            portfolio_returns = np.dot(year_returns, weights)
            portfolio_value *= np.prod(1 + portfolio_returns)
        results[sim] = portfolio_value
    return results


# 6. Evaluate glide paths
# Change the name of the weight variable
  # You can adjust this value as needed

def evaluate_glide_paths(glide_paths, future_expenditure, acceptable_deficit_probability):
    all_results = {}
    filtered_results = {}

    for i, glide_path in enumerate(glide_paths):
        print(f"Simulating glide path {i+1}")
        results = simulate_portfolio(glide_path)
        surpluses = results - future_expenditure
        
        downside_shortfall = np.mean(surpluses[surpluses < 0]) if any(surpluses < 0) else 0
        upside_potential = np.mean(surpluses[surpluses > 0]) if any(surpluses > 0) else 0
        probability_of_deficit = np.mean(results < future_expenditure)
        risk_adjusted_upside = upside_potential / abs(downside_shortfall) if downside_shortfall != 0 else float('inf')
        
        all_results[f'glide_path_{i+1}'] = {
            'results': results,
            'downside_shortfall': downside_shortfall,
            'upside_potential': upside_potential,
            'probability_of_deficit': probability_of_deficit,
            'risk_adjusted_upside': risk_adjusted_upside
        }
        
        print(f"Glide path {i+1}:")
        print(f"  Downside Shortfall: ${downside_shortfall:.2f}")
        print(f"  Upside Potential: ${upside_potential:.2f}")
        print(f"  Probability of Deficit: {probability_of_deficit:.2%}")
        print(f"  Risk-Adjusted Upside Potential: {risk_adjusted_upside:.4f}")
        
        # Step 1: Filter based on acceptable probability of deficit
        if probability_of_deficit <= acceptable_deficit_probability:
            filtered_results[f'glide_path_{i+1}'] = all_results[f'glide_path_{i+1}']

    # Save all results to Excel
    df_results = pd.DataFrame({
        'Glide Path': [f'glide_path_{i+1}' for i in range(len(glide_paths))],
        'Downside Shortfall': [all_results[f'glide_path_{i+1}']['downside_shortfall'] for i in range(len(glide_paths))],
        'Upside Potential': [all_results[f'glide_path_{i+1}']['upside_potential'] for i in range(len(glide_paths))],
        'Probability of Deficit': [all_results[f'glide_path_{i+1}']['probability_of_deficit'] for i in range(len(glide_paths))],
        'Risk-Adjusted Upside': [all_results[f'glide_path_{i+1}']['risk_adjusted_upside'] for i in range(len(glide_paths))]
    })
    
    excel_filename = 'simulation_results_15y/all_glide_path_results.xlsx'
    df_results.to_excel(excel_filename, index=False)
    print(f"All glide path results saved to '{excel_filename}'")

    if not filtered_results:
        print("No glide paths met the acceptable probability of deficit threshold.")
        return all_results, None

    # Step 2: Select the best glide path based on maximum risk-adjusted upside potential
    best_glide_path_key = max(filtered_results, key=lambda k: filtered_results[k]['risk_adjusted_upside'])
    best_glide_path_index = int(best_glide_path_key.split('_')[2]) - 1

    print("\nBest Glide Path:")
    print(f"Glide Path {best_glide_path_index + 1}")
    print(f"  Downside Shortfall: ${filtered_results[best_glide_path_key]['downside_shortfall']:.2f}")
    print(f"  Upside Potential: ${filtered_results[best_glide_path_key]['upside_potential']:.2f}")
    print(f"  Probability of Deficit: {filtered_results[best_glide_path_key]['probability_of_deficit']:.2%}")
    print(f"  Risk-Adjusted Upside Potential: {filtered_results[best_glide_path_key]['risk_adjusted_upside']:.4f}")

    return all_results, best_glide_path_index

# Use this function after generating glide paths

all_results, best_glide_path_index = evaluate_glide_paths(glide_paths, FUTURE_EXPENDITURE, ACCEPTABLE_DEFICIT_PROBABILITY)

best_glide_path = None  # Initialize best_glide_path to None

if best_glide_path_index is not None:
    best_glide_path = glide_paths[best_glide_path_index]
    best_results = all_results[f'glide_path_{best_glide_path_index + 1}']
    best_downside_shortfall = best_results['downside_shortfall']
    best_upside_potential = best_results['upside_potential']
    best_probability_of_deficit = best_results['probability_of_deficit']
    best_risk_adjusted_upside = best_results['risk_adjusted_upside']

    # 1. Plot and save the best glide path
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, YEARS + 1), best_glide_path, marker='o')
    plt.xlabel('Year')
    plt.ylabel('Portfolio Number')
    plt.title(f'Best Glide Path (Path {best_glide_path_index + 1})')
    plt.ylim(0, NUM_PORTFOLIOS + 1)
    plt.grid(True)

    # Annotate each point
    for year, portfolio in enumerate(best_glide_path, 1):
        plt.annotate(f'{portfolio}', (year, portfolio), textcoords="offset points", xytext=(0,-10), ha='center')

    plt.tight_layout()
    plt.savefig('simulation_results_15y/best_glide_path.png', dpi=300, bbox_inches='tight')
    plt.close()

    print("Best glide path plot saved to 'simulation_results_15y/best_glide_path.png'")

    # 2. Create and save histogram for the best glide path (Monte Carlo simulation)
    best_glide_path_results = best_results['results']
    
    plt.figure(figsize=(10, 6))
    plt.hist(best_glide_path_results, bins=50, edgecolor='black')
    plt.axvline(x=FUTURE_EXPENDITURE, color='r', linestyle='--', label='Future Expenditure')
    plt.axvline(x=FUTURE_EXPENDITURE + best_upside_potential, color='g', linestyle='--', label='Upside Potential')
    plt.axvline(x=FUTURE_EXPENDITURE + best_downside_shortfall, color='k', linestyle='--', label='Downside Shortfall')
    plt.xlabel('Portfolio Value')
    plt.ylabel('Frequency')
    plt.title('Histogram of Monte Carlo Simulation Results for Best Glide Path')

    # Format x-axis labels as integers
    plt.gca().xaxis.set_major_formatter(plt.FuncFormatter(format_as_integer))

    # Add annotations
    plt.annotate(f'Downside Shortfall: ${best_downside_shortfall:.2f}', 
                 xy=(FUTURE_EXPENDITURE+best_downside_shortfall, plt.gca().get_ylim()[1]),
                 xytext=(10, -10), 
                 textcoords='offset points',
                 ha='left', va='top',
                 bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.5),
                 arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))

    plt.annotate(f'Upside Potential: ${best_upside_potential:.2f}', 
                 xy=(FUTURE_EXPENDITURE + best_upside_potential, plt.gca().get_ylim()[1]),
                 xytext=(10, -40), 
                 textcoords='offset points',
                 ha='left', va='top',
                 bbox=dict(boxstyle='round,pad=0.5', fc='lightblue', alpha=0.5),
                 arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))

    plt.annotate(f'Probability of Deficit: {best_probability_of_deficit:.2%}', 
                 xy=(FUTURE_EXPENDITURE, plt.gca().get_ylim()[1]),
                 xytext=(10, -70), 
                 textcoords='offset points',
                 ha='left', va='top',
                 bbox=dict(boxstyle='round,pad=0.5', fc='pink', alpha=0.5),
                 arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))

    plt.legend()
    plt.savefig('simulation_results_15y/best_glide_path_monte_carlo_histogram.png', dpi=300, bbox_inches='tight')
    plt.close()

    print("Histogram for best glide path (Monte Carlo simulation) saved to 'simulation_results_15y/best_glide_path_monte_carlo_histogram.png'")

    # Continue with the rest of your analysis and plotting...

else:
    print("No suitable glide path found. Consider adjusting the acceptable probability of deficit.")
    print("Skipping best glide path plotting and analysis.")
    # You might want to exit the script here or take some other action
    # sys.exit("No suitable glide path found. Exiting.")

# Save the actual simulation data for each glide path to parquet
simulation_data = {}
for i, glide_path in enumerate(glide_paths):
    key = f'glide_path_{i+1}'
    simulation_data[key] = all_results[key]['results']

df_simulations = pd.DataFrame(simulation_data)
simulations_filename = 'simulation_results_15y/glide_path_simulations.parquet'
df_simulations.to_parquet(simulations_filename, engine='pyarrow')
print(f"Simulation data saved to '{simulations_filename}'")


# 7. Historical data analysis
# Check if best_glide_path exists
if 'best_glide_path' not in locals() or best_glide_path is None:
    print("No suitable glide path was found. Skipping historical data analysis.")
    sys.exit("Exiting due to lack of suitable glide path.")


print("\n7. Historical data analysis")
# Load historical data
historical_data = pd.read_excel("SPY AGG historical data.xlsx")
historical_data['Dates'] = pd.to_datetime(historical_data['Dates'])
historical_data.set_index('Dates', inplace=True)

# Calculate daily returns
historical_data['SPY_return'] = historical_data['SPY'].pct_change()
historical_data['AGG_return'] = historical_data['AGG'].pct_change()

historical_data = historical_data.dropna()


# Function to create rolling windows
def create_rolling_windows(data, window_size, step_size):
    windows = []
    start_date = data.index[0]
    end_date = data.index[-1]
    while start_date + BDay(window_size) <= end_date:
        window = data.loc[start_date:start_date + BDay(window_size)]
        if len(window) >= window_size * 0.9:  # Allow for some missing data
            windows.append(window)
        start_date += BDay(step_size)
    return windows
    
    print(f"Created {len(windows)} rolling windows")
    return windows

# Create rolling windows
window_size = 252 * YEARS  # 15 years of trading days
step_size = 5  # Approximately one week

print(f"Total days in historical data: {len(historical_data)}")
print(f"Window size: {window_size}")
print(f"Step size: {step_size}")

rolling_windows = create_rolling_windows(historical_data, window_size, step_size)

# Create historical_returns
historical_returns = np.array([
    np.column_stack((window['SPY_return'].values, window['AGG_return'].values, np.full(len(window), RISK_FREE_RATE/252)))
    for window in rolling_windows
])

# print(f"Shape of historical_returns: {historical_returns.shape}")

# Simulate portfolio value using historical data
def simulate_portfolio_historical(glide_path):
    # print(f"Starting simulation with glide path: {glide_path}")
    # print(f"Number of rolling windows: {len(rolling_windows)}")
    # print(f"Shape of historical_returns: {historical_returns.shape}")
    
    results = np.zeros(len(rolling_windows))
    for i, window in enumerate(historical_returns):
        portfolio_value = INITIAL_INVESTMENT
        # print(f"Starting window {i} with initial investment: {portfolio_value}")
        for year in range(YEARS):
            weights = portfolios[glide_path[year] - 1]
            year_start = year * 252
            year_end = (year + 1) * 252
            year_returns = window[year_start:year_end]
            portfolio_returns = np.dot(year_returns, weights)
            portfolio_value *= np.prod(1 + portfolio_returns)
            # print(f"  Year {year + 1}: Portfolio value = {portfolio_value:.2f}")
        results[i] = portfolio_value
        # print(f"Window {i} final portfolio value: {portfolio_value:.2f}")
    
    print(f"Simulation complete. Results shape: {results.shape}")
    return results

# Historical analysis
print("\nPerforming historical analysis on the best glide path...")
best_glide_path_historical_results = simulate_portfolio_historical(best_glide_path)

# Calculate historical metrics
historical_surpluses = best_glide_path_historical_results - FUTURE_EXPENDITURE
historical_downside_shortfall = np.mean(historical_surpluses[historical_surpluses < 0]) if any(historical_surpluses < 0) else 0
historical_upside_potential = np.mean(historical_surpluses[historical_surpluses > 0]) if any(historical_surpluses > 0) else 0
historical_probability_of_deficit = np.mean(best_glide_path_historical_results < FUTURE_EXPENDITURE)
historical_risk_adjusted_upside = historical_upside_potential / abs(historical_downside_shortfall) if historical_downside_shortfall != 0 else float('inf')

print(f"\nHistorical Analysis Results:")
print(f"  Downside Shortfall: ${historical_downside_shortfall:.2f}")
print(f"  Upside Potential: ${historical_upside_potential:.2f}")
print(f"  Probability of Deficit: {historical_probability_of_deficit:.2%}")
print(f"  Risk-Adjusted Upside Potential: {historical_risk_adjusted_upside:.4f}")

# Plot histogram of historical results
plt.figure(figsize=(10, 6))
plt.hist(best_glide_path_historical_results, bins=50, edgecolor='black')
plt.axvline(x=FUTURE_EXPENDITURE, color='r', linestyle='--', label='Future Expenditure')
plt.axvline(x=FUTURE_EXPENDITURE + historical_upside_potential, color='g', linestyle='--', label='Upside Potential')
plt.axvline(x=FUTURE_EXPENDITURE + historical_downside_shortfall, color='k', linestyle='--', label='Downside Shortfall')
plt.xlabel('Portfolio Value')
plt.ylabel('Frequency')
plt.title('Histogram of Historical Simulation Results for Best Glide Path')

# Format x-axis labels as integers
plt.gca().xaxis.set_major_formatter(plt.FuncFormatter(format_as_integer))

# Add annotations
plt.annotate(f'Downside Shortfall: ${historical_downside_shortfall:.2f}', 
             xy=(FUTURE_EXPENDITURE + historical_downside_shortfall, plt.gca().get_ylim()[1]),
             xytext=(10, -10), 
             textcoords='offset points',
             ha='left', va='top',
             bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.5),
             arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))

plt.annotate(f'Upside Potential: ${historical_upside_potential:.2f}', 
             xy=(FUTURE_EXPENDITURE + historical_upside_potential, plt.gca().get_ylim()[1]),
             xytext=(10, -40), 
             textcoords='offset points',
             ha='left', va='top',
             bbox=dict(boxstyle='round,pad=0.5', fc='lightblue', alpha=0.5),
             arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))

plt.annotate(f'Probability of Deficit: {historical_probability_of_deficit:.2%}', 
             xy=(FUTURE_EXPENDITURE, plt.gca().get_ylim()[1]),
             xytext=(10, -70), 
             textcoords='offset points',
             ha='left', va='top',
             bbox=dict(boxstyle='round,pad=0.5', fc='pink', alpha=0.5),
             arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))

plt.legend()
plt.savefig('simulation_results_15y/best_glide_path_historical_histogram.png', dpi=300, bbox_inches='tight')
plt.close()

print("Histogram for best glide path (historical analysis) saved to 'simulation_results_15y/best_glide_path_historical_histogram.png'")

