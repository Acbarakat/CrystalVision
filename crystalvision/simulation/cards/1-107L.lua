return {
  gained_elements = { "Fire", "Ice", "Wind", "Earth", "Lightning", "Water" },
  on_enter = function(ctx)
    ctx:remove_all_forwards_from_game()
  end
}
