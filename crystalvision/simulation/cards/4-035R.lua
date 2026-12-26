-- Cid Randell (4-035R): If you control [Card Name (Remedi)], Cid Randell
-- gains +1000 power.
-- When your opponent's Forward enters the field, if your opponent doesn't pay
-- 《1》, dull that Forward.
return {
    power_grants = { { amount = 1000, scale = "self", control_name = "Remedi" } },
    character_enter_filter = { kind = "Forward", scope = "opponent" },
    on_character_enter = function(ctx)
        if ctx:may_pay({ "any" }, "opponent") then return end
        local entered = ctx:entered()
        if entered and entered:is_on_field() then entered:dull() end
    end,
}
