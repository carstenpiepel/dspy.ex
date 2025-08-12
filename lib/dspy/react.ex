defmodule Dspy.ReAct do
  @moduledoc """
  Reasoning and Acting (ReAct) module for DSPy for building agents that can use tools.

  The module takes a signature and a list of available tools and iteratively asks the
  language model to reason about the current situation. The language model can decide
  to call a tool to retrieve additional information about the situation or to finish
  the task instead if it has enough information to do so.
  """

  use Dspy.Module

  defstruct [:signature, :react, :extract, :tools, :max_iters]

  @type t :: %__MODULE__{
          signature: Dspy.Signature.t(),
          react: Dspy.ReAct.Predict.t(),
          extract: Dspy.ChainOfThought.t(),
          tools: [Dspy.Tool.t()],
          max_iters: non_neg_integer()
        }

  defmodule Predict do
    @moduledoc """
    Basic prediction module for DSPy.

    The Predict module takes a signature and generates predictions
    by constructing prompts and calling the language model.
    """

    use Dspy.Module

    defstruct [:signature, :examples, :max_retries]

    @type t :: %__MODULE__{
            signature: Dspy.Signature.t(),
            examples: [Dspy.Example.t()],
            max_retries: non_neg_integer()
          }

    @doc """
    Create a new Predict module.
    """
    def new(signature, opts \\ []) do
      %__MODULE__{
        signature: get_signature(signature),
        examples: Keyword.get(opts, :examples, []),
        max_retries: Keyword.get(opts, :max_retries, 3)
      }
    end

    @impl true
    def forward(predict, inputs) do
      with :ok <- Dspy.Signature.validate_inputs(predict.signature, inputs),
           {:ok, prompt} <- build_prompt(predict, inputs),
           {:ok, response} <- generate_with_retries(prompt, predict.max_retries),
           {:ok, outputs} <- parse_response(predict, response) do
        prediction = Dspy.Prediction.new(outputs)
        {:ok, prediction}
      else
        {:error, reason} -> {:error, reason}
      end
    end

    defp get_signature(signature) when is_atom(signature) do
      signature.signature()
    end

    defp get_signature(signature), do: signature

    defp build_prompt(predict, inputs) do
      prompt_template = Dspy.Signature.to_prompt(predict.signature, predict.examples)

      filled_prompt =
        Enum.reduce(inputs, prompt_template, fn {key, value}, acc ->
          placeholder = "[input]"
          field_name = String.capitalize(Atom.to_string(key))
          String.replace(acc, "#{field_name}: #{placeholder}", "#{field_name}: #{value}")
        end)

      {:ok, filled_prompt}
    end

    defp generate_with_retries(prompt, retries) do
      case Dspy.LM.generate(%{prompt: prompt, response_format: %{type: "json_object"}}) do
        {:ok, response} ->
          {:ok, response}

        {:error, _reason} when retries > 0 ->
          Process.sleep(1000)
          generate_with_retries(prompt, retries - 1)

        {:error, reason} ->
          {:error, reason}
      end
    end

    defp parse_response(predict, response_text) do
      case Dspy.Signature.parse_outputs(predict.signature, response_text) do
        {:error, reason} -> {:error, reason}
        outputs when is_map(outputs) -> {:ok, outputs}
        other -> {:error, {:parse_failed, other}}
      end
    end
  end

  # @doc """
  # Define a reasoning schema for structured output.
  # """
  # def reasoning_schema do
  #   %{
  #     type: "object",
  #     properties: %{
  #       reasoning_steps: %{
  #         type: "object",
  #         properties: %{
  #           next_thought: %{type: "integer"},
  #           next_tool_name: %{type: "string"},
  #           next_tool_args: %{
  #             type: "array",
  #             items: %{
  #               type: "object",
  #               properties: %{
  #                 type: %{type: "string", enum: ["string", "number", "integer", "boolean", "object", "array", "null"]},
  #                 name: %{type: "string"},
  #                 value: %{type: ["string", "number", "integer", "boolean", "object", "array", "null"]}
  #               },
  #               required: ["type", "name", "value"]
  #             }
  #           }
  #         },
  #         required: ["next_thought", "next_tool_name", "next_tool_args"]
  #       },
  #       final_answer: %{
  #         type: "string",
  #         description: "The final answer or conclusion"
  #       },
  #       confidence: %{
  #         type: "number",
  #         minimum: 0,
  #         maximum: 1,
  #         description: "Confidence level in the answer (0-1)"
  #       }
  #     },
  #     required: ["reasoning_steps", "final_answer"]
  #   }
  # end

  @doc """
  Create a new ReAct module.
  """
  def new(signature, tools \\ [], opts \\ []) do
    signature = get_signature(signature)
    tools = get_tools(tools)

    instructions =
      cond do
        is_binary(signature.instructions) -> signature.instructions
        true -> ""
      end

    instructions =
      instructions <>
        """
        You are an agent. In each episode, you will be given the fields {inputs}
        as input. And you can see your past trajectory so far. Your goal is to
        use one or more of the supplied tools to collect any necessary
        information for producing {outputs}.\nTo do this, you will interleave
        next_thought, next_tool_name, and next_tool_args in each turn, and also
        when finishing the task. After each tool call, you receive a resulting
        observation, which gets appended to your trajectory.\nWhen writing
        next_thought, you may reason about the current situation and plan for
        future steps. When selecting the next_tool_name and its next_tool_args,
        the tool must be one of:\n
        """

    instructions =
      instructions <>
        for t <- tools, i <- 0..length(tools), reduce: "" do
          acc -> acc <> "(#{i + 1}) #{t}\n"
        end

    instructions =
      instructions <>
        "\nWhen providing `next_tool_args`, the value inside the field must be in JSON format."

    react_signature =
      Dspy.Signature.new(
        signature.name,
        description: signature.description,
        input_fields:
          signature.input_fields ++
            [
              %{
                name: :trajectory,
                type: :string,
                description: "Past trajectory",
                required: true,
                default: nil
              }
            ],
        output_fields:
          signature.output_fields ++
            [
              %{
                name: :next_thought,
                type: :string,
                description: "Thoughts about the current situation and next steps",
                required: true,
                default: nil
              },
              %{
                name: :next_tool_name,
                type: :string,
                description: "Name of the next tool to call",
                required: true,
                default: nil
              },
              %{
                name: :next_tool_args,
                type: :string,
                description: "List of arguments to supply when calling the next tool",
                required: true,
                default: []
              }
            ],
        instructions: instructions
      )

    extract_signature =
      Dspy.Signature.new(
        signature.name,
        description: signature.description,
        input_fields: signature.input_fields,
        output_fields:
          signature.output_fields ++
            [
              %{
                name: :trajectory,
                type: :string,
                description: "Past trajectory",
                required: true,
                default: nil
              }
            ],
        instructions: signature.instructions
      )

    %__MODULE__{
      signature: signature,
      react: Dspy.Predict.new(react_signature),
      extract: Dspy.ChainOfThought.new(extract_signature),
      tools: get_tools(tools),
      max_iters: Keyword.get(opts, :max_iters, 3)
    }
  end

  @impl true
  def forward(react, inputs) do
    {max_iters, inputs} = Map.pop(inputs, :max_iters, react.max_iters)

    trajectory =
      Enum.reduce_while(0..max_iters, %{}, fn index, acc ->
        dbg(react_with_trajectory(react, acc, index, inputs))
      end)

    {:ok, extract_prediction} = call_with_retries(react.extract, 0, trajectory, inputs)

    prediction =
      Dspy.Prediction.new(
        extract_prediction.attrs,
        extract_prediction.completions,
        extract_prediction.metadata
      )

    Dspy.Prediction.put(prediction, :trajectory, trajectory)
  end

  defp get_signature(signature) when is_atom(signature) do
    signature.signature()
  end

  defp get_signature(signature), do: signature

  defp get_tools(tools) when is_list(tools) do
    tools =
      for t <- tools do
        get_tool(t)
      end

    finish_tool =
      Dspy.Tools.new_tool(
        "finish",
        "Marks the task as complete. That is, signals that all information for producing the outputs, i.e. {outputs}, are now available to be extracted.",
        &finish/0
      )

    tools ++ [finish_tool]
  end

  defp get_tool(tool) when is_function(tool) do
    Dspy.Tools.new_tool(Keyword.get(Function.info(tool), :name), nil, tool)
  end

  defp get_tool(%Dspy.Tools.Tool{} = tool) do
    tool
  end

  defp react_with_trajectory(react, trajectory, index, inputs) do
    with {:ok, react_prediction} =
           call_with_retries(react.react, 3, trajectory, inputs),
         trajectory = append_trajectory(trajectory, index, react_prediction),
         {:ok, trajectory} = execute_tool(react, trajectory, index, react_prediction) do
      if react_prediction.nex_tool_name == "finish" do
        {:halt, trajectory}
      else
        {:cont, trajectory}
      end
    end
  end

  defp call_with_retries(module, retries, trajectory, inputs) do
    case Dspy.Module.forward(module, Map.put(inputs, :trajectory, format_trajectory(trajectory))) do
      {:ok, response} ->
        {:ok, response}

      {:error, _reason} when retries > 0 ->
        Process.sleep(1000)
        call_with_retries(module, retries - 1, trajectory, inputs)

      {:error, reason} ->
        {:error, reason}
    end
  end

  defp append_trajectory(trajectory, index, prediction) do
    trajectory
    |> Map.put("thought_#{index}", prediction.attrs.next_thought)
    |> Map.put("tool_name_#{index}", prediction.attrs.next_tool_name)
    |> Map.put("tool_args_#{index}", prediction.attrs.next_tool_args)
  end

  defp execute_tool(react, trajectory, index, prediction) do
    {:ok, next_tool_name} =
      case prediction.attrs.next_tool_name do
        t when is_binary(t) and byte_size(t) > 0 ->
          {:ok, prediction.attrs.next_tool_name}

        t when is_nil(t) or (is_binary(t) and byte_size(t) == 0) ->
          {:error, "The model did not respond with a next tool name."}

        t ->
          {:error, "The model did not respond with a valid next tool name: '#{t}'."}
      end

    {:ok, next_tool} =
      case Enum.find(react.tools, fn t ->
             Atom.to_string(t.name) == next_tool_name
           end) do
        nil -> {:error, "Could not find the next tool by name: '#{next_tool_name}'"}
        t -> {:ok, t}
      end

    case Dspy.Tools.execute_tool(next_tool, prediction.attrs.next_tool_args) do
      {:ok, result} ->
        trajectory =
          Map.put(trajectory, "observation_#{index}", result)

        {:ok, trajectory}

      {:error, reason} ->
        {:error, "Execution error in #{next_tool_name}: #{reason}"}
    end
  end

  defp format_trajectory(trajectory) do
    {:ok, formatted} = Dspy.Adapters.ChatAdapter.format(Map.to_list(trajectory))
    formatted
  end

  defp finish() do
    {:ok, "Completed."}
  end
end
