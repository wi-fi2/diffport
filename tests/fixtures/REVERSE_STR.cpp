// Fixture: a string passed by reference and changed in place, plus a return value.
#include <bits/stdc++.h>
using namespace std;
int f_gold ( string & s ) {
  int n = s . length ( );
  for ( int i = 0;
  i < n / 2;
  i ++ ) swap ( s [ i ], s [ n - i - 1 ] );
  cout << "reversed";
  return n;
}


//TOFILL

int main() {
    int n_success = 0;
    vector<string> param0 {"abc","hello world","x","geeks","ab","racecar","0101","zz top","q","abcdefgh"};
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
