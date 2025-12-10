#include <cstdio>

extern "C" float lambda_thing(float x, float y)
{
  auto f = [=](float z)
  {
    return x + y * z;
  };
  float sum = 0;
  for(int i = 0; i < 10; i++) {
    sum += f(i);
  }
  return sum;
}

int main(int argc, char* argv[])
{
  float result = lambda_thing(3.14f, -1.2f);
  printf("%f\n", result);
  return 0;
}

