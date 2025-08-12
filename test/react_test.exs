defmodule DspyReactTest do
  use ExUnit.Case

  defmodule MockLM do
    @behaviour Dspy.LM
    defstruct []

    def generate(_lm, request) do
      # Extract the question from the prompt
      _prompt = hd(request.messages).content
      IO.inspect(_prompt)
      response = %{
        choices: [
          %{
            message: %{
              role: "agent",
              content:
                ~s(Next_thought: I need to add two numbers.\n
                Next_tool_name: foo\n
                Next_tool_args: {"a": 1, "b": 2}\n)
            },
            finish_reason: "stop"
          }
        ],
        usage: %{
          prompt_tokens: 10,
          completion_tokens: 5,
          total_tokens: 15
        }
      }

      {:ok, response}
    end

    def supports?(_lm, _feature), do: true
  end

  defmodule TestSignature1 do
    use Dspy.Signature

    input_field(:a, :int, "a")
    input_field(:b, :int, "b")
    output_field(:c, :int, "c", required: false)
  end

  setup do
    # Configure with mock LM
    #mock_lm = %MockLM{}
    #Dspy.configure(lm: mock_lm)
    lm = %Dspy.LM.OpenAI{
      model: "gpt-4o-mini",
      api_key: System.get_env("OPENAI_API_KEY")
    }
    Dspy.configure(lm: lm)
    :ok
  end

  describe "react module" do
    test "test tool calling without typespecs" do
      # Create a simple tool for testing
      foo = fn a, b -> a + b end

      # Create ReAct struct with the foo tool
      react = Dspy.ReAct.new(TestSignature1, [foo])

      inputs = %{a: 1, b: 2}

      assert {:ok, _prediction} = Dspy.Module.forward(react, inputs)
    end
  end
end
