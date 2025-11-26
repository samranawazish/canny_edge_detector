import numpy as np

def matrix_rank(A, th=1e-5): #threshold for avoiding zero and can handle small numbers
    A = A.astype(float)  
    m, n = A.shape #getting matrix shape
    rank = 0
    
    for col in range(n):
        # Find row that has non_zerovalue
        non_zerovalue = None
        for row in range(rank, m):
            if abs(A[row, col]) > th:
                non_zerovalue = row
                break
        if non_zerovalue is None:
            continue  #if found no non_zerovalue in this column
        
        # Swapping rows
        A[[rank, non_zerovalue]] = A[[non_zerovalue, rank]]
        
        # Normalize row that has non_zerovalue
        A[rank] = A[rank] / A[rank, col]
        
        # Eliminate below non_zerovalue
        for row in range(rank+1, m):
            A[row] = A[row] - A[row, col] * A[rank]
        
        rank += 1 #increase rank
    
    return rank

A = np.array([[1, 2, 3],
              [3, 6, 6],])

print("Rank of A matrix is:", matrix_rank(A))
def matrix_rank(B, th=1e-5): #threshold for avoiding zero and can handle small numbers
    B = B.astype(float)  
    m, n = B.shape #getting matrix shape
    rank = 0
    
    for col in range(n):
        # Find row that has non_zerovalue
        non_zerovalue = None
        for row in range(rank, m):
            if abs(B[row, col]) > th:
                non_zerovalue = row
                break
        if non_zerovalue is None:
            continue  #if found no non_zerovalue in this column
        
        # Swap rows
        B[[rank, non_zerovalue]] = B[[non_zerovalue, rank]]
        
        # Normalize row that has non_zerovalue
        B[rank] = B[rank] / B[rank, col]
        
        # Eliminate below non_zerovalue
        for row in range(rank+1, m):
            B[row] = B[row] - B[row, col] * B[rank]
        
        rank += 1 #increase rank
    
    return rank

B = np.array([[1, 2, 3],
              [4, 5, 6],
              [7, 8, 9]])

print("Rank of B matrix is:", matrix_rank(B))