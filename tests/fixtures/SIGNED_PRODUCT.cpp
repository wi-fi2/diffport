// Fixture: every dataset test is defined, but random inputs in the same ranges can overflow `int`,
// which is undefined behaviour; the oracle must discard those inputs.
#include <bits/stdc++.h>
using namespace std;
int f_gold ( int x, int y ) {
  return x * y;
}


//TOFILL

int main() {
    int n_success = 0;
    vector<int> param0 {1,100000,2,7,3,20000,5,9,4,10};
    vector<int> param1 {100000,1,30000,8,9,3,11,12,20000,6};
    for(int i = 0; i < param0.size(); ++i)
    {
        if(f_filled(param0[i],param1[i]) == f_gold(param0[i],param1[i]))
        {
            n_success+=1;
        }
    }
    cout << "#Results:" << " " << n_success << ", " << param0.size();
    return 0;
}
