-- Kefka (4-080L): When Kefka enters the field, choose 1 Forward or Monster
-- opponent controls. Break it.
-- BLOCKED (not scripted): You can put a total of 3 Forwards or Monsters you
-- control into the Break Zone to play Kefka from your hand onto the field.
-- The engine has no alternative play cost.
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({
            scope = "opponent", any_of = { { kind = "Forward" }, { kind = "Monster" } },
        })
        if target then target:destroy() end
    end,
}
