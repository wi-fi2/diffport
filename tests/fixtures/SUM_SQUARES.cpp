// A hand-written fixture in the TransCoder-test layout (not from the dataset).
#include <bits/stdc++.h>
using namespace std;
int f_gold ( int arr [ ], int n ) {
  int s = 0;
  for ( int i = 0;
  i < n;
  i ++ ) s += arr [ i ] * arr [ i ];
  return s;
}


//TOFILL

int main() {
    int n_success = 0;
    vector<vector<int>> param0 {{1,2,3},{-4,5},{7},{0,0,0,0},{9,9,9,9,9,9},{-1},{3,1,2},{10,20},{5,5},{8,1,6,2}};
    vector<int> param1 {3,2,1,4,6,1,3,2,2,4};
    for(int i = 0; i < param0.size(); ++i)
    {
        if(f_filled(&param0[i].front(),param1[i]) == f_gold(&param0[i].front(),param1[i]))
        {
            n_success+=1;
        }
    }
    cout << "#Results:" << " " << n_success << ", " << param0.size();
    return 0;
}
