// Fixture: unsigned arithmetic that wraps, which a Rust port must reproduce.
#include <bits/stdc++.h>
using namespace std;
unsigned int f_gold ( unsigned int n ) {
  unsigned int r = 1;
  for ( unsigned int i = 2;
  i <= n;
  i ++ ) r *= i;
  return r;
}


//TOFILL

int main() {
    int n_success = 0;
    vector<unsigned int> param0 {1,2,5,10,13,20,25,30,33,40};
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
