-- Tidus (X): cheaper per X Forward; Brave with Yuna; draws when Yuna leaves.
return {
    cost_reduction_per_category = { category = "X", amount = 1 },
    conditional_keywords = { { keyword = "Brave", control_name = "Yuna" } },
    global_leave = true,
    on_leave_field = function(ctx)
        if ctx:leave_zone() == "break_zone"
            and ctx:event_player() == ctx.controller
            and ctx:left_card_name() == "Yuna"
        then
            ctx:draw(2)
        end
    end,
}
