// Fixture: a dataset test overflows `int` in the gold function itself, so the case is noise.
#include <bits/stdc++.h>
using namespace std;
int f_gold ( int x ) {
  return x * x * x;
}


//TOFILL

int main() {
    int n_success = 0;
    vector<int> param0 {1,-2000,3,500,1290,-1290,7,100,2000,-7};
    for(int i = 0; i < param0.size(); ++i)
    {
        if(f_filled(param0[i]) == f_gold(param0[i]))
        {
            n_success+=1;
        }
    }
    cout << "#Results:" << " " << n_success << ", " << param0.size();
    return 0;
}
