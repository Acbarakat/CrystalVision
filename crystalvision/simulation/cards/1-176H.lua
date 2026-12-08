return {
  replace_break_zone_with_removal = true,
  on_enter = function(ctx)
    local target = ctx:choose_forward()
    if target then target:return_to_hand() end
  end,
  on_ex_burst = function(ctx)
    local target = ctx:choose_forward()
    if target then target:return_to_hand() end
  end
}
