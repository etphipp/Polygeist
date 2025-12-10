#include <cstdio>

extern "C" float lambda_thing(float x, float y)
{
  auto f = [=](float z)
  {
    return x + y * z;
  };
  return f(x);
}

int main(int argc, char* argv[])
{
  float result = lambda_thing(3.14f, -1.2f);
  printf("%f\n", result);
  return 0;
}


